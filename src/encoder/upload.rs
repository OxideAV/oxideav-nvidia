use oxideav_core::{Error, PixelFormat, Result, VideoFrame, VideoPlane};

/// Validated 8-bit 4:2:0 input. Keep references into the caller's frame
/// until the driver unlocks the NV12 surface.
pub(super) struct Upload<'a> {
    width: usize,
    height: usize,
    y: &'a VideoPlane,
    chroma: Chroma<'a>,
}

enum Chroma<'a> {
    Planar(&'a VideoPlane, &'a VideoPlane),
    Uv(&'a VideoPlane),
    Vu(&'a VideoPlane),
}

fn validate(plane: &VideoPlane, bytes: usize, rows: usize) -> Result<()> {
    // Padding at the end of the final row is optional.
    let end = (rows - 1)
        .checked_mul(plane.stride)
        .and_then(|offset| offset.checked_add(bytes));
    if plane.stride < bytes || !end.is_some_and(|n| n <= plane.data.len()) {
        return Err(Error::invalid("nvidia: short input plane or stride"));
    }
    Ok(())
}

impl<'a> Upload<'a> {
    pub(super) fn new(
        frame: &'a VideoFrame,
        format: PixelFormat,
        width: usize,
        height: usize,
    ) -> Result<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(Error::invalid("nvidia: NV12 requires even dimensions"));
        }
        let (y, chroma) = match (format, frame.image_planes()) {
            (PixelFormat::Yuv420P, [y, u, v]) => {
                validate(u, width / 2, height / 2)?;
                validate(v, width / 2, height / 2)?;
                (y, Chroma::Planar(u, v))
            }
            (PixelFormat::Nv12 | PixelFormat::Nv21, [y, uv]) => {
                validate(uv, width, height / 2)?;
                (
                    y,
                    if format == PixelFormat::Nv12 {
                        Chroma::Uv(uv)
                    } else {
                        Chroma::Vu(uv)
                    },
                )
            }
            _ => {
                return Err(Error::invalid(
                    "nvidia: unexpected image planes for input format",
                ));
            }
        };
        validate(y, width, height)?;
        Ok(Self {
            width,
            height,
            y,
            chroma,
        })
    }

    pub(super) fn buffer_len(&self, pitch: usize) -> Result<usize> {
        if pitch < self.width {
            return Err(Error::invalid("nvidia: short NV12 destination pitch"));
        }
        self.height
            .checked_add(self.height / 2)
            .and_then(|rows| rows.checked_mul(pitch))
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or_else(|| Error::invalid("nvidia: NV12 surface dimensions overflow"))
    }

    /// Called on a locked surface of exactly `buffer_len(pitch)` bytes.
    pub(super) fn write(&self, dst: &mut [u8], pitch: usize) {
        let (luma, uv) = dst.split_at_mut(pitch * self.height);
        let width = self.width;
        let copy_plane = |dest: &mut [u8], src: &VideoPlane| {
            if src.stride == width && pitch == width {
                dest.copy_from_slice(&src.data[..dest.len()]);
            } else {
                for (d, s) in dest
                    .chunks_exact_mut(pitch)
                    .zip(src.data.chunks(src.stride))
                {
                    d[..width].copy_from_slice(&s[..width]);
                }
            }
        };
        copy_plane(luma, self.y);
        match self.chroma {
            Chroma::Uv(src) => copy_plane(uv, src),
            Chroma::Vu(src) => {
                for (d, s) in uv.chunks_exact_mut(pitch).zip(src.data.chunks(src.stride)) {
                    for (pair, &[v, u]) in d[..width]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(s[..width].as_chunks::<2>().0)
                    {
                        *pair = [u, v];
                    }
                }
            }
            Chroma::Planar(u, v) => {
                for ((dst, u), v) in uv
                    .chunks_exact_mut(pitch)
                    .zip(u.data.chunks(u.stride))
                    .zip(v.data.chunks(v.stride))
                {
                    for ((pair, &u), &v) in
                        dst[..width].as_chunks_mut::<2>().0.iter_mut().zip(u).zip(v)
                    {
                        *pair = [u, v];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(stride: usize, src: &[u8]) -> VideoPlane {
        VideoPlane {
            stride,
            data: src.to_vec(),
        }
    }

    #[test]
    fn padded_planes_and_a_short_final_padding_preserve_visible_samples() {
        let y = plane(
            5,
            &[
                1, 2, 3, 4, 0, 5, 6, 7, 8, 0, 9, 10, 11, 12, 0, 13, 14, 15, 16,
            ],
        );
        for (format, chroma) in [
            (
                PixelFormat::Yuv420P,
                vec![plane(3, &[41, 42, 0, 43, 44]), plane(2, &[81, 82, 83, 84])],
            ),
            (
                PixelFormat::Nv12,
                vec![plane(5, &[41, 81, 42, 82, 0, 43, 83, 44, 84])],
            ),
            (
                PixelFormat::Nv21,
                vec![plane(5, &[81, 41, 82, 42, 0, 83, 43, 84, 44])],
            ),
        ] {
            let mut frame = VideoFrame {
                pts: None,
                planes: vec![y.clone()],
            };
            frame.planes.extend(chroma);
            frame.set_palette(vec![1, 2, 3]);
            let upload = Upload::new(&frame, format, 4, 4).unwrap();
            for pitch in [4, 9] {
                let mut actual = vec![255; upload.buffer_len(pitch).unwrap()];
                upload.write(&mut actual, pitch);
                let visible: Vec<_> = actual
                    .chunks_exact(pitch)
                    .flat_map(|r| &r[..4])
                    .copied()
                    .collect();
                assert_eq!(
                    visible,
                    [
                        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 41, 81, 42, 82, 43,
                        83, 44, 84
                    ]
                );
                assert!(
                    actual
                        .chunks_exact(pitch)
                        .all(|r| r[4..].iter().all(|&x| x == 255))
                );
            }
        }
    }

    #[test]
    fn packed_nv12_copies_only_visible_rows() {
        let f = VideoFrame {
            pts: None,
            planes: vec![plane(2, &[1, 2, 3, 4, 5]), plane(2, &[6, 7, 8])],
        };
        let input = Upload::new(&f, PixelFormat::Nv12, 2, 2).unwrap();
        let mut out = [0; 6];
        input.write(&mut out, 2);
        assert_eq!(out, [1, 2, 3, 4, 6, 7]);
        assert!(input.buffer_len(1).is_err());
        assert!(input.buffer_len(usize::MAX).is_err());
        assert!(Upload::new(&f, PixelFormat::Nv12, 1, 2).is_err());
        assert!(Upload::new(&f, PixelFormat::Yuv420P, 2, 2).is_err());
    }

    #[test]
    fn incomplete_planes_are_rejected_before_upload() {
        for (format, strides) in [
            (PixelFormat::Nv12, vec![4, 4]),
            (PixelFormat::Yuv420P, vec![4, 2, 2]),
        ] {
            let frame = VideoFrame {
                pts: None,
                planes: strides
                    .iter()
                    .enumerate()
                    .map(|(i, &stride)| {
                        plane(stride, &vec![0; stride * if i == 0 { 4 } else { 2 }])
                    })
                    .collect(),
            };
            for i in 0..strides.len() {
                let mut short = frame.clone();
                short.planes[i].data.pop();
                assert!(Upload::new(&short, format, 4, 4).is_err());
                let mut narrow = frame.clone();
                narrow.planes[i].stride -= 1;
                assert!(Upload::new(&narrow, format, 4, 4).is_err());
            }
        }
    }
}

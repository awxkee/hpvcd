/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#![allow(unreachable_pub)]

/// Allocate and fill a vector without aborting the process on allocation
/// failure. Use this only for image-sized or otherwise potentially large
/// buffers; small fixed/scratch allocations should keep ordinary `vec!`.
macro_rules! try_vec {
    ($value:expr; $len:expr, $what:expr) => {{
        let len = $len;
        let value = $value;
        let element_size = core::mem::size_of_val(&value);
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| $crate::error::DecodeError::AllocationFailed {
                what: $what,
                bytes: len.saturating_mul(element_size),
            })?;
        out.resize(len, value);
        out
    }};
}
mod act;
#[cfg(all(feature = "avx", target_arch = "x86_64"))]
mod avx;
mod bitreader;
mod cabac;
mod color;
mod config;
mod deblock;
mod decode;
mod decoder;
mod demux;
mod dpb;
mod error;
mod exec;
mod fast_divide;
mod fmt;
mod heif;
mod ibc;
mod info;
mod inter;
mod intra;
mod limits;
mod mc;
mod metadata;
mod motion;
#[cfg(all(feature = "neon", target_arch = "aarch64"))]
mod neon;
mod palette;
mod plane;
mod reconstruct;
mod rps;
mod sao;
mod settings;
#[cfg(all(feature = "sse", any(target_arch = "x86", target_arch = "x86_64")))]
mod sse;
mod threadpool;
mod tiles;
mod transform;
mod video;
mod wpp;
mod yuv;

pub use color::{Cicp, ColorMetadata, MatrixCoefficients, Primaries, TransferFunction};
pub use decoder::Decoder;
pub use error::DecodeError;
pub use fmt::{
    BitDepth, ChromaFormat, ImageBuffer, PlanarImage, PlaneBuffer, PlaneLayout, SampleBuf,
    SamplePlane, YuvBuffer,
};
pub use info::{ImageInfo, read_heic_info, read_heic_info_with_limits};
pub use limits::ParseLimits;
pub use metadata::{CleanAperture, ContentLightLevel, Metadata, Orientation, PixelAspectRatio};
pub use settings::{DecodeThreads, HeicSettings};
pub use video::{FrameYuv, VideoDecoder, VideoFrame, decode_hevc, decode_hevc_frame_at};

#[derive(Clone, Copy, Default)]
struct HevcVisibleCrop {
    left: usize,
    top: usize,
}

struct DecodedGainMapImage {
    width: u32,
    height: u32,
    chroma_width: u32,
    chroma_height: u32,
    y: SampleBuf,
    cb: Option<SampleBuf>,
    cr: Option<SampleBuf>,
    chroma: ChromaFormat,
    bit_depth: BitDepth,
    color: ColorMetadata,
    orientation: Orientation,
}

struct OrientedImage {
    width: u32,
    height: u32,
    pixels: ImageBuffer,
    alpha: Option<SampleBuf>,
}

#[inline]
fn visible_crop_from_hvcc(hvcc: &[u8]) -> HevcVisibleCrop {
    config::parse_hvcc_full(hvcc)
        .ok()
        .map(|(sps, _)| HevcVisibleCrop {
            left: sps.crop_left as usize,
            top: sps.crop_top as usize,
        })
        .unwrap_or_default()
}

fn plane_window<T: Copy + Default>(
    data: Vec<T>,
    src_w: usize,
    src_h: usize,
    crop_left: usize,
    crop_top: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<PlaneBuffer<T>, DecodeError> {
    if dst_w == 0 || dst_h == 0 {
        return Ok(PlaneBuffer::tight(Vec::new(), dst_w, dst_h));
    }

    #[allow(clippy::manual_checked_ops)]
    let rows = if src_w == 0 {
        0
    } else {
        (data.len() / src_w).min(src_h)
    };
    let direct = rows != 0
        && crop_left.checked_add(dst_w).is_some_and(|end| end <= src_w)
        && crop_top.checked_add(dst_h).is_some_and(|end| end <= rows)
        && crop_top
            .checked_mul(src_w)
            .and_then(|v| v.checked_add(crop_left))
            .and_then(|offset| {
                (dst_h - 1)
                    .checked_mul(src_w)
                    .and_then(|rows| offset.checked_add(rows))
                    .and_then(|v| v.checked_add(dst_w))
                    .map(|end| (offset, end))
            })
            .is_some_and(|(_, end)| end <= data.len());

    if direct {
        let offset = crop_top * src_w + crop_left;
        return Ok(PlaneBuffer::from_parts(
            data,
            PlaneLayout {
                width: dst_w,
                height: dst_h,
                stride: src_w,
                offset,
            },
        ));
    }

    let len = dst_w
        .checked_mul(dst_h)
        .ok_or_else(|| DecodeError::Bitstream("visible plane dimensions overflow usize".into()))?;
    let mut out = try_vec![T::default(); len, "visible image plane"];
    if rows == 0 || src_w == 0 || data.is_empty() {
        return Ok(PlaneBuffer::tight(out, dst_w, dst_h));
    }
    let src_y0 = crop_top.min(rows - 1);
    let src_x0 = crop_left.min(src_w - 1);
    for (row, dst) in out.chunks_exact_mut(dst_w).enumerate() {
        let src_y = (src_y0 + row).min(rows - 1);
        let src_base = src_y * src_w;
        let available = (data.len() - src_base).min(src_w);
        if available == 0 {
            continue;
        }
        let src_x = src_x0.min(available - 1);
        let copy = dst_w.min(available - src_x);
        let (exact, pad) = dst.split_at_mut(copy);
        exact.copy_from_slice(&data[src_base + src_x..src_base + src_x + copy]);
        if !pad.is_empty() {
            pad.fill(data[src_base + src_x + copy - 1]);
        }
    }
    Ok(PlaneBuffer::tight(out, dst_w, dst_h))
}

fn visible_native_planes<T: Copy + Default>(
    planes: yuv::NativePlanes<T>,
    dw: usize,
    dh: usize,
    crop: HevcVisibleCrop,
) -> Result<PlanarImage<T>, DecodeError> {
    let y = plane_window(
        planes.y,
        planes.width,
        planes.height,
        crop.left,
        crop.top,
        dw,
        dh,
    )?;
    if planes.chroma.is_monochrome() {
        return Ok(PlanarImage {
            y,
            cb: None,
            cr: None,
        });
    }

    let sub_w = planes.chroma.sub_w();
    let sub_h = planes.chroma.sub_h();
    let coded_cw = planes.width.div_ceil(sub_w);
    let coded_ch = planes.height.div_ceil(sub_h);
    let cw = dw.div_ceil(sub_w);
    let ch = dh.div_ceil(sub_h);
    let crop_cx = crop.left / sub_w;
    let crop_cy = crop.top / sub_h;
    Ok(PlanarImage {
        y,
        cb: Some(plane_window(
            planes.cb, coded_cw, coded_ch, crop_cx, crop_cy, cw, ch,
        )?),
        cr: Some(plane_window(
            planes.cr, coded_cw, coded_ch, crop_cx, crop_cy, cw, ch,
        )?),
    })
}

fn native_to_visible_buffer(
    planes: yuv::NativeYuvPlanes,
    dw: usize,
    dh: usize,
    crop: HevcVisibleCrop,
) -> Result<YuvBuffer, DecodeError> {
    match planes {
        yuv::NativeYuvPlanes::U8(planes) => {
            Ok(YuvBuffer::U8(visible_native_planes(planes, dw, dh, crop)?))
        }
        yuv::NativeYuvPlanes::U16(planes) => {
            Ok(YuvBuffer::U16(visible_native_planes(planes, dw, dh, crop)?))
        }
    }
}

/// Decoded HDR gain map carried as a HEIF auxiliary image.
#[derive(Clone, Debug)]
pub struct GainMap {
    /// Luma-plane dimensions.
    pub width: u32,
    pub height: u32,
    /// Dimensions of each chroma plane. Both are zero for monochrome maps.
    pub chroma_width: u32,
    pub chroma_height: u32,
    /// Gain-map luma samples.
    pub y: SampleBuf,
    /// Gain-map blue-difference chroma samples. `None` for monochrome maps.
    pub cb: Option<SampleBuf>,
    /// Gain-map red-difference chroma samples. `None` for monochrome maps.
    pub cr: Option<SampleBuf>,
    /// Chroma subsampling signaled by the gain-map HEVC SPS. The explicit
    /// chroma dimensions remain authoritative after display orientation; this
    /// matters for a 90°/270° rotation of a coded 4:2:2 map.
    pub chroma: ChromaFormat,
    pub bit_depth: BitDepth,
    /// Color signalling attached to the gain-map item. This matters for
    /// converting a three-channel gain map from YCbCr to RGB gains.
    pub color: ColorMetadata,
    /// Source orientation from the gain-map item. Display-ready decode applies
    /// it to all present gain-map planes; raw-YUV decode leaves the samples in
    /// coded orientation, matching the parent image planes.
    pub orientation: Orientation,
    /// Opaque metadata item directly associated with the gain-map auxiliary
    /// image. Apple files normally store an XMP packet containing fields such
    /// as `HDRGainMapVersion` and `HDRGainMapHeadroom`.
    pub metadata: Option<Vec<u8>>,
}

impl GainMap {
    /// Number of gain channels represented by the decoded auxiliary image.
    #[inline]
    pub fn channels(&self) -> usize {
        if self.chroma.is_monochrome() { 1 } else { 3 }
    }
}

/// Strided, typed gain-map planes returned by [`Decoder::decode_yuv`].
#[derive(Clone, Debug)]
pub struct GainMapFrame {
    pub planes: YuvBuffer,
    pub bit_depth: BitDepth,
    pub chroma: ChromaFormat,
    pub color: ColorMetadata,
    pub orientation: Orientation,
    pub metadata: Option<Vec<u8>>,
}

impl GainMapFrame {
    #[inline]
    pub fn width(&self) -> usize {
        self.planes.width()
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.planes.height()
    }

    #[inline]
    pub fn channels(&self) -> usize {
        if self.chroma.is_monochrome() { 1 } else { 3 }
    }

    pub fn into_packed(self) -> Result<GainMap, DecodeError> {
        let width = self.planes.width() as u32;
        let height = self.planes.height() as u32;
        let (chroma_width, chroma_height) = match &self.planes {
            YuvBuffer::U8(planes) => planes
                .cb
                .as_ref()
                .map(|plane| (plane.width() as u32, plane.height() as u32))
                .unwrap_or((0, 0)),
            YuvBuffer::U16(planes) => planes
                .cb
                .as_ref()
                .map(|plane| (plane.width() as u32, plane.height() as u32))
                .unwrap_or((0, 0)),
        };
        let (y, cb, cr) = match self.planes {
            YuvBuffer::U8(planes) => (
                SampleBuf::U8(planes.y.into_tight()?),
                planes
                    .cb
                    .map(|plane| plane.into_tight().map(SampleBuf::U8))
                    .transpose()?,
                planes
                    .cr
                    .map(|plane| plane.into_tight().map(SampleBuf::U8))
                    .transpose()?,
            ),
            YuvBuffer::U16(planes) => (
                SampleBuf::U16(planes.y.into_tight()?),
                planes
                    .cb
                    .map(|plane| plane.into_tight().map(SampleBuf::U16))
                    .transpose()?,
                planes
                    .cr
                    .map(|plane| plane.into_tight().map(SampleBuf::U16))
                    .transpose()?,
            ),
        };
        Ok(GainMap {
            width,
            height,
            chroma_width,
            chroma_height,
            y,
            cb,
            cr,
            chroma: self.chroma,
            bit_depth: self.bit_depth,
            color: self.color,
            orientation: self.orientation,
            metadata: self.metadata,
        })
    }
}

/// Zero-copy-or-minimal-copy raw YCbCr result. Single-item HEIC images retain
/// their decoder allocation and expose the visible crop through plane offsets
/// and strides. Grid images are naturally tightly packed.
#[derive(Clone, Debug)]
pub struct DecodedYuv {
    pub planes: YuvBuffer,
    pub alpha: Option<SamplePlane>,
    pub gain_map: Option<GainMapFrame>,
    pub bit_depth: BitDepth,
    pub chroma: ChromaFormat,
    /// How to interpret the planes: the SPS VUI color description when it
    /// specifies a matrix, otherwise the item's `colr` CICP; plus any ICC.
    pub color: ColorMetadata,
    pub orientation: Orientation,
    pub clean_aperture: Option<CleanAperture>,
    pub pixel_aspect_ratio: Option<PixelAspectRatio>,
    pub exif: Option<Vec<u8>>,
}

impl DecodedYuv {
    #[inline]
    pub fn width(&self) -> usize {
        self.planes.width()
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.planes.height()
    }
}

/// Packed display-ready 8-bit RGB output.
#[derive(Clone, Debug)]
pub struct Rgb8Image {
    /// Interleaved RGB samples, exactly three bytes per pixel.
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// A fully decoded HEIF/HEIC image.
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB pixels, typed to the source bit depth.
    pub pixels: ImageBuffer,
    pub alpha: Option<SampleBuf>,
    /// Optional Apple HDR gain-map auxiliary image.
    pub gain_map: Option<GainMap>,
    pub bit_depth: BitDepth,
    pub color: ColorMetadata,
    pub orientation: Orientation,
    pub content_light_level: Option<ContentLightLevel>,
    /// Clean aperture (`clap` property) read from the item properties, if present.
    pub clean_aperture: Option<CleanAperture>,
    /// Pixel aspect ratio (`pasp` property). `None` means assume 1:1 (square pixels).
    pub pixel_aspect_ratio: Option<PixelAspectRatio>,
    pub exif: Option<Vec<u8>>,
}

/// Keep malformed optional auxiliary images non-fatal, while still surfacing
/// allocation failure instead of aborting the process.
fn optional_auxiliary<T>(result: Result<T, DecodeError>) -> Result<Option<T>, DecodeError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(err @ DecodeError::AllocationFailed { .. }) => Err(err),
        Err(_) => Ok(None),
    }
}

/// Decode the optional alpha auxiliary image (`auxl`) into a luma-only plane,
/// applying the alpha HEVC conformance-window offset. `clap` is intentionally
/// not applied here.
fn decode_alpha_plane_native(
    decoder: &Decoder,
    file: &[u8],
    heif: &heif::HeifFile,
    dw: usize,
    dh: usize,
) -> Result<Option<SamplePlane>, DecodeError> {
    match heif.alpha.as_ref() {
        None => Ok(None),
        Some(heif::HeifImageSource::Item(alpha)) => {
            decode_alpha_item_native(decoder, file, alpha, dw, dh)
        }
        Some(heif::HeifImageSource::Grid(grid)) => {
            decode_alpha_grid_native(decoder, file, grid, dw, dh)
        }
    }
}

/// Alpha stored as one coded HEVC item covering the whole image.
fn decode_alpha_item_native(
    decoder: &Decoder,
    file: &[u8],
    alpha: &heif::HeifItem,
    dw: usize,
    dh: usize,
) -> Result<Option<SamplePlane>, DecodeError> {
    if alpha.hvcc.is_empty() {
        return Ok(None);
    }
    let (Ok(start), Ok(length)) = (
        usize::try_from(alpha.data_offset),
        usize::try_from(alpha.data_length),
    ) else {
        return Ok(None);
    };
    let Some(end) = start.checked_add(length) else {
        return Ok(None);
    };
    let Some(sample) = file.get(start..end) else {
        return Ok(None);
    };
    let Some((planes, _)) = optional_auxiliary(decode_hevc_item_native(
        sample,
        &alpha.hvcc,
        decoder.exec(),
        Some(decoder.pool()),
    ))?
    else {
        return Ok(None);
    };
    let crop = visible_crop_from_hvcc(&alpha.hvcc);
    let plane = match planes {
        yuv::NativeYuvPlanes::U8(planes) => SamplePlane::U8(plane_window(
            planes.y,
            planes.width,
            planes.height,
            crop.left,
            crop.top,
            dw,
            dh,
        )?),
        yuv::NativeYuvPlanes::U16(planes) => SamplePlane::U16(plane_window(
            planes.y,
            planes.width,
            planes.height,
            crop.left,
            crop.top,
            dw,
            dh,
        )?),
    };
    Ok(Some(plane))
}

/// Alpha stored as tiles: an alpha `grid` item, or one alpha auxiliary per tile
/// of a tiled primary. The tiles are stitched exactly like color tiles and the
/// luma plane of the result is the alpha plane.
fn decode_alpha_grid_native(
    decoder: &Decoder,
    file: &[u8],
    grid: &heif::GridInfo,
    dw: usize,
    dh: usize,
) -> Result<Option<SamplePlane>, DecodeError> {
    fn fit<T: Copy + Default>(
        plane: PlaneBuffer<T>,
        dw: usize,
        dh: usize,
    ) -> Result<PlaneBuffer<T>, DecodeError> {
        let (width, height) = (plane.width(), plane.height());
        if width == dw && height == dh {
            return Ok(plane);
        }
        plane_window(plane.into_tight()?, width, height, 0, 0, dw, dh)
    }

    let Some(decoded) = optional_auxiliary(decode_native_grid_image(decoder, file, grid))? else {
        return Ok(None);
    };
    Ok(Some(match decoded.planes {
        YuvBuffer::U8(planes) => SamplePlane::U8(fit(planes.y, dw, dh)?),
        YuvBuffer::U16(planes) => SamplePlane::U16(fit(planes.y, dw, dh)?),
    }))
}

/// Decode alpha for display-ready RGB output and tightly pack the visible rows.
fn decode_alpha_plane(
    decoder: &Decoder,
    file: &[u8],
    heif: &heif::HeifFile,
    dw: usize,
    dh: usize,
) -> Result<Option<SampleBuf>, DecodeError> {
    decode_alpha_plane_native(decoder, file, heif, dw, dh)?
        .map(|plane| match plane {
            SamplePlane::U8(plane) => plane.into_tight().map(SampleBuf::U8),
            SamplePlane::U16(plane) => plane.into_tight().map(SampleBuf::U16),
        })
        .transpose()
}

impl DecodedGainMapImage {
    fn apply_orientation(self, pool: Option<&threadpool::ThreadPool>) -> Result<Self, DecodeError> {
        let Self {
            width,
            height,
            chroma_width,
            chroma_height,
            y,
            cb,
            cr,
            chroma,
            bit_depth,
            color,
            orientation,
        } = self;
        let (oriented_width, oriented_height) = oriented_dimensions(width, height, orientation);
        let (oriented_chroma_width, oriented_chroma_height) = if chroma.is_monochrome() {
            (0, 0)
        } else {
            oriented_dimensions(chroma_width, chroma_height, orientation)
        };
        Ok(Self {
            width: oriented_width,
            height: oriented_height,
            chroma_width: oriented_chroma_width,
            chroma_height: oriented_chroma_height,
            y: rotate_sample_buf(y, width, height, orientation, pool)?,
            cb: cb
                .map(|plane| {
                    rotate_sample_buf(plane, chroma_width, chroma_height, orientation, pool)
                })
                .transpose()?,
            cr: cr
                .map(|plane| {
                    rotate_sample_buf(plane, chroma_width, chroma_height, orientation, pool)
                })
                .transpose()?,
            chroma,
            bit_depth,
            color,
            orientation,
        })
    }
}

fn rotate_sample_buf(
    samples: SampleBuf,
    width: u32,
    height: u32,
    orientation: Orientation,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<SampleBuf, DecodeError> {
    let (w, h) = (width as usize, height as usize);
    match samples {
        SampleBuf::U8(samples) => rotate_luma(w, h, samples, orientation, pool).map(SampleBuf::U8),
        SampleBuf::U16(samples) => {
            rotate_luma(w, h, samples, orientation, pool).map(SampleBuf::U16)
        }
    }
}

fn decode_gain_map_frame_item(
    decoder: &Decoder,
    file: &[u8],
    item: &heif::HeifItem,
) -> Result<GainMapFrame, DecodeError> {
    let start = usize::try_from(item.data_offset)
        .map_err(|_| DecodeError::Bitstream("gain-map data offset exceeds usize".into()))?;
    let length = usize::try_from(item.data_length)
        .map_err(|_| DecodeError::Bitstream("gain-map data length exceeds usize".into()))?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| DecodeError::Bitstream("gain-map data range overflows usize".into()))?;
    let sample = file
        .get(start..end)
        .ok_or_else(|| DecodeError::Bitstream("gain-map data extends past file end".into()))?;
    let (planes, vui_color) =
        decode_hevc_item_native(sample, &item.hvcc, decoder.exec(), Some(decoder.pool()))?;
    let crop = visible_crop_from_hvcc(&item.hvcc);
    let (coded_w, coded_h) = planes.dims();
    let (fallback_w, fallback_h) = config::parse_hvcc_full(&item.hvcc)
        .ok()
        .map(|(sps, _)| {
            (
                sps.width.saturating_sub(sps.crop_left + sps.crop_right),
                sps.height.saturating_sub(sps.crop_top + sps.crop_bottom),
            )
        })
        .unwrap_or((coded_w as u32, coded_h as u32));
    let width = if item.display_w == 0 {
        fallback_w
    } else {
        item.display_w
    };
    let height = if item.display_h == 0 {
        fallback_h
    } else {
        item.display_h
    };
    decoder.check_dims(width as usize, height as usize)?;
    let bit_depth = planes.bit_depth();
    let chroma = planes.chroma();
    Ok(GainMapFrame {
        planes: native_to_visible_buffer(planes, width as usize, height as usize, crop)?,
        bit_depth,
        chroma,
        color: coded_color_metadata(&item.color, vui_color),
        orientation: item.orientation,
        metadata: None,
    })
}

fn decode_gain_map_frame_grid(
    decoder: &Decoder,
    file: &[u8],
    grid: &heif::GridInfo,
) -> Result<GainMapFrame, DecodeError> {
    let decoded = decode_native_grid_image(decoder, file, grid)?;
    let item_color = if grid.color.is_empty() {
        grid.tiles
            .iter()
            .find(|tile| !tile.color.is_empty())
            .map(|tile| &tile.color)
            .unwrap_or(&grid.tiles[0].color)
    } else {
        &grid.color
    };
    Ok(GainMapFrame {
        planes: decoded.planes,
        bit_depth: decoded.bit_depth,
        chroma: decoded.chroma,
        color: coded_color_metadata(item_color, decoded.vui_color),
        orientation: grid.orientation,
        metadata: None,
    })
}

fn decode_gain_map_frame(
    decoder: &Decoder,
    file: &[u8],
    heif: &heif::HeifFile,
) -> Result<Option<GainMapFrame>, DecodeError> {
    let Some(gain) = heif.gain_map.as_ref() else {
        return Ok(None);
    };
    let result = match &gain.image {
        heif::HeifImageSource::Item(item) => decode_gain_map_frame_item(decoder, file, item),
        heif::HeifImageSource::Grid(grid) => decode_gain_map_frame_grid(decoder, file, grid),
    };
    let Some(mut decoded) = optional_auxiliary(result)? else {
        return Ok(None);
    };
    decoded.metadata = gain.metadata.clone();
    Ok(Some(decoded))
}

fn decode_gain_map(
    decoder: &Decoder,
    file: &[u8],
    heif: &heif::HeifFile,
    apply_orientation: bool,
) -> Result<Option<GainMap>, DecodeError> {
    let Some(frame) = decode_gain_map_frame(decoder, file, heif)? else {
        return Ok(None);
    };
    let packed = frame.into_packed()?;
    if !apply_orientation {
        return Ok(Some(packed));
    }
    let decoded = DecodedGainMapImage {
        width: packed.width,
        height: packed.height,
        chroma_width: packed.chroma_width,
        chroma_height: packed.chroma_height,
        y: packed.y,
        cb: packed.cb,
        cr: packed.cr,
        chroma: packed.chroma,
        bit_depth: packed.bit_depth,
        color: packed.color,
        orientation: packed.orientation,
    }
    .apply_orientation(Some(decoder.pool()))?;
    Ok(Some(GainMap {
        width: decoded.width,
        height: decoded.height,
        chroma_width: decoded.chroma_width,
        chroma_height: decoded.chroma_height,
        y: decoded.y,
        cb: decoded.cb,
        cr: decoded.cr,
        chroma: decoded.chroma,
        bit_depth: decoded.bit_depth,
        color: decoded.color,
        orientation: decoded.orientation,
        metadata: packed.metadata,
    }))
}

/// Color signalling for raw-YCbCr output. The SPS VUI describes how the
/// samples were actually coded (matrix, range), so a VUI with a specified
/// matrix wins over the item's `colr` CICP; the item's ICC profile is kept.
/// iPhone HEICs depend on this: their primary has only an ICC `colr` and
/// signals full-range BT.601 in the VUI alone.
fn coded_color_metadata(item_color: &ColorMetadata, vui_color: Cicp) -> ColorMetadata {
    let mut color = item_color.clone();
    if vui_color.matrix != MatrixCoefficients::Unspecified {
        color.cicp = Some(vui_color);
    }
    color
}

/// Color encoding for the YCbCr→RGB step. The VUI describes how the samples
/// were coded, so a VUI with a specified matrix wins; otherwise the item's
/// `colr` CICP; otherwise (ICC-only or no `colr`) the MIAF default, full-range
/// BT.601. A `colr` that itself leaves the matrix unspecified is converted as
/// BT.601 too, matching libheif, FFmpeg and ImageIO.
fn rgb_color_encoding(vui_color: Cicp, item_color: &ColorMetadata) -> Cicp {
    if vui_color.matrix != MatrixCoefficients::Unspecified {
        vui_color
    } else {
        item_color.color_encoding()
    }
}

/// Decode a HEIF/HEIC file and return typed, owning, strided raw YCbCr
/// planes using a default [`Decoder`]. Eight-bit items use `u8`; 10/12-bit
/// items use `u16`. Single-item images retain coded stride and padding.
pub fn decode_heic_yuv(file: &[u8]) -> Result<DecodedYuv, DecodeError> {
    Decoder::default().decode_yuv(file)
}

/// Decode typed, strided raw YCbCr planes with one explicit settings value.
pub fn decode_heic_yuv_with_settings(
    file: &[u8],
    settings: &HeicSettings,
) -> Result<DecodedYuv, DecodeError> {
    Decoder::from_settings(*settings).decode_yuv(file)
}

pub(crate) fn decode_heic_yuv_with(
    decoder: &Decoder,
    file: &[u8],
) -> Result<DecodedYuv, DecodeError> {
    let heif = heif::parse(
        file,
        decoder.limits(),
        heif::HeifParseOptions {
            load_alpha: decoder.decodes_alpha(),
            load_gain_map: decoder.decodes_gain_map(),
        },
    )?;

    if let Some(grid) = &heif.grid {
        return decode_grid_yuv(decoder, file, grid, &heif);
    }

    let start = usize::try_from(heif.primary.data_offset)
        .map_err(|_| DecodeError::Bitstream("image data offset exceeds usize".into()))?;
    let length = usize::try_from(heif.primary.data_length)
        .map_err(|_| DecodeError::Bitstream("image data length exceeds usize".into()))?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| DecodeError::Bitstream("image data range overflows usize".into()))?;
    let sample = file
        .get(start..end)
        .ok_or_else(|| DecodeError::Bitstream("image data extends past file end".into()))?;
    let (planes, vui_color) = decode_hevc_item_native(
        sample,
        &heif.primary.hvcc,
        decoder.exec(),
        Some(decoder.pool()),
    )?;
    let width = heif.primary.display_w as usize;
    let height = heif.primary.display_h as usize;
    decoder.check_dims(width, height)?;
    let bit_depth = planes.bit_depth();
    let chroma = planes.chroma();
    let crop = visible_crop_from_hvcc(&heif.primary.hvcc);
    let visible = native_to_visible_buffer(planes, width, height, crop)?;
    let alpha = if decoder.decodes_alpha() {
        decode_alpha_plane_native(decoder, file, &heif, width, height)?
    } else {
        None
    };
    let gain_map = if decoder.decodes_gain_map() {
        decode_gain_map_frame(decoder, file, &heif)?
    } else {
        None
    };

    Ok(DecodedYuv {
        planes: visible,
        alpha,
        gain_map,
        bit_depth,
        chroma,
        color: coded_color_metadata(&heif.primary.color, vui_color),
        orientation: heif.primary.orientation,
        clean_aperture: heif.primary.clap,
        pixel_aspect_ratio: heif.primary.pasp,
        exif: heif.exif,
    })
}

/// Immutable per-grid context for the YUV band workers.
struct YuvGridCtx<'a> {
    file: &'a [u8],
    exec: &'a exec::ExecContext,
    tiles: &'a [heif::HeifItem],
    fallback_hvcc: &'a [u8],
    params: Option<&'a GridParams<'a>>,
    cols: usize,
    out_w: usize,
    out_h: usize,
    cw: usize,
    ch: usize,
    tile_w: usize,
    tile_h: usize,
    tile_cw: usize,
    tile_ch: usize,
    tile_crop_left: usize,
    tile_crop_top: usize,
    sub_w: usize,
    sub_h: usize,
    has_chroma: bool,
}

/// Sample type of a native YUV grid output. The decoder reconstructs every
/// picture in `u16` planes; tiles are stored straight from those into the
/// output, narrowing 8-bit content on the way.
trait NativeGridSample: Copy + Default + Send {
    /// Whether pictures of this bit depth are output in this sample type.
    fn holds(bit_depth: BitDepth) -> bool;
    fn from_decoded(sample: u16) -> Self;
    /// Store decoded samples into `dst`; both slices have the same length.
    fn store_decoded(dst: &mut [Self], src: &[u16]);
}

impl NativeGridSample for u8 {
    #[inline]
    fn holds(bit_depth: BitDepth) -> bool {
        bit_depth == BitDepth::Eight
    }

    #[inline]
    fn from_decoded(sample: u16) -> Self {
        sample as u8
    }

    #[inline]
    fn store_decoded(dst: &mut [Self], src: &[u16]) {
        for (dst, &sample) in dst.iter_mut().zip(src) {
            *dst = sample as u8;
        }
    }
}

impl NativeGridSample for u16 {
    #[inline]
    fn holds(bit_depth: BitDepth) -> bool {
        bit_depth != BitDepth::Eight
    }

    #[inline]
    fn from_decoded(sample: u16) -> Self {
        sample
    }

    #[inline]
    fn store_decoded(dst: &mut [Self], src: &[u16]) {
        dst.copy_from_slice(src);
    }
}

/// Split a row-major plane into per-tile scanline segments: `out[tile][y]` is
/// the part of output scanline `row * tile_h + y` that grid tile
/// `row * cols + col` covers. All widths are in samples. The segments are
/// disjoint, so every tile can be filled by a different worker, and their
/// lengths are already clipped to the plane's right and bottom edges.
fn split_tile_segments<T>(
    plane: &mut [T],
    plane_w: usize,
    tile_w: usize,
    tile_h: usize,
    cols: usize,
    rows: usize,
) -> Vec<Vec<&mut [T]>> {
    let mut out: Vec<Vec<&mut [T]>> = (0..cols.saturating_mul(rows)).map(|_| Vec::new()).collect();
    if plane_w == 0 || tile_w == 0 || tile_h == 0 {
        return out;
    }
    for (y, line) in plane.chunks_exact_mut(plane_w).enumerate() {
        let row = y / tile_h;
        if row >= rows {
            break;
        }
        for (col, seg) in line.chunks_mut(tile_w).take(cols).enumerate() {
            out[row * cols + col].push(seg);
        }
    }
    out
}

/// Run `fill(index, job)` for every job, one pool job each when `pool` has more
/// than one thread, else in order on the calling thread. The first error wins.
/// Grids use one job per tile rather than per tile row, which keeps every
/// worker busy on grids with fewer tile rows than threads.
fn for_each_job<J, F>(
    pool: Option<&threadpool::ThreadPool>,
    jobs: Vec<J>,
    fill: F,
) -> Result<(), DecodeError>
where
    J: Send,
    F: Fn(usize, J) -> Result<(), DecodeError> + Send + Sync,
{
    let pool = match pool {
        Some(pool) if pool.threads() > 1 && jobs.len() > 1 => pool,
        _ => {
            for (index, job) in jobs.into_iter().enumerate() {
                fill(index, job)?;
            }
            return Ok(());
        }
    };
    let jobs: Vec<std::sync::Mutex<Option<J>>> = jobs
        .into_iter()
        .map(|job| std::sync::Mutex::new(Some(job)))
        .collect();
    let error = std::sync::Mutex::new(None);
    threadpool::parallel_for(pool, jobs.len(), |index| {
        if error.lock().unwrap().is_some() {
            return;
        }
        let Some(job) = jobs[index].lock().unwrap().take() else {
            return;
        };
        if let Err(err) = fill(index, job) {
            error.lock().unwrap().get_or_insert(err);
        }
    });
    match error.into_inner().unwrap() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Decode grid tile `tile_idx` and copy its planes into its scanline segments
/// (see [`split_tile_segments`]).
fn stitch_native_yuv_tile<T: NativeGridSample>(
    ctx: &YuvGridCtx<'_>,
    tile_idx: usize,
    y_rows: &mut [&mut [T]],
    cb_rows: &mut [&mut [T]],
    cr_rows: &mut [&mut [T]],
) -> Result<(), DecodeError> {
    // Nothing of this tile is visible: skip decoding it.
    if y_rows.is_empty() {
        return Ok(());
    }
    let Some(tile) = ctx.tiles.get(tile_idx) else {
        return Ok(());
    };
    let Ok(start) = usize::try_from(tile.data_offset) else {
        return Ok(());
    };
    let Ok(length) = usize::try_from(tile.data_length) else {
        return Ok(());
    };
    let Some(end) = start.checked_add(length) else {
        return Ok(());
    };
    let Some(sample) = ctx.file.get(start..end) else {
        return Ok(());
    };
    let hvcc = if tile.hvcc.is_empty() {
        ctx.fallback_hvcc
    } else {
        &tile.hvcc
    };
    if hvcc.is_empty() {
        return Ok(());
    }
    let Some((planes, _)) = optional_auxiliary(decode_grid_tile::<U16StillPicture>(
        ctx.params, sample, hvcc, ctx.exec,
    ))?
    else {
        return Ok(());
    };
    if !T::holds(planes.bit_depth) {
        return Ok(());
    }
    if planes.width == 0 || planes.height == 0 {
        return Ok(());
    }

    let crop_left = ctx.tile_crop_left.min(planes.width - 1);
    let crop_top = ctx.tile_crop_top.min(planes.height - 1);
    for (y, dst) in y_rows.iter_mut().enumerate() {
        let copy_w = dst.len();
        let src_y = (crop_top + y).min(planes.height - 1);
        let src_base = src_y * planes.width;
        if src_base >= planes.y.len() {
            continue;
        }
        let available = (planes.y.len() - src_base).min(planes.width);
        if available == 0 {
            continue;
        }
        let src_x = crop_left.min(available - 1);
        let exact = copy_w.min(available - src_x);
        let (copied, pad) = dst.split_at_mut(exact);
        T::store_decoded(
            copied,
            &planes.y[src_base + src_x..src_base + src_x + exact],
        );
        if !pad.is_empty() {
            pad.fill(T::from_decoded(planes.y[src_base + src_x + exact - 1]));
        }
    }

    if !ctx.has_chroma || planes.cb.is_empty() || planes.cr.is_empty() {
        return Ok(());
    }
    let plane_cw = planes.width.div_ceil(ctx.sub_w);
    let plane_ch = planes.height.div_ceil(ctx.sub_h);
    if plane_cw == 0 || plane_ch == 0 {
        return Ok(());
    }
    let crop_left = (ctx.tile_crop_left / ctx.sub_w).min(plane_cw - 1);
    let crop_top = (ctx.tile_crop_top / ctx.sub_h).min(plane_ch - 1);
    for (y, (cb_dst, cr_dst)) in cb_rows.iter_mut().zip(cr_rows.iter_mut()).enumerate() {
        let copy_w = cb_dst.len().min(cr_dst.len());
        let src_y = (crop_top + y).min(plane_ch - 1);
        let src_base = src_y * plane_cw;
        if src_base >= planes.cb.len() || src_base >= planes.cr.len() {
            continue;
        }
        let available = (planes.cb.len() - src_base)
            .min(plane_cw)
            .min((planes.cr.len() - src_base).min(plane_cw));
        if available == 0 {
            continue;
        }
        let src_x = crop_left.min(available - 1);
        let exact = copy_w.min(available - src_x);

        let (copied, pad) = cb_dst[..copy_w].split_at_mut(exact);
        T::store_decoded(
            copied,
            &planes.cb[src_base + src_x..src_base + src_x + exact],
        );
        if !pad.is_empty() {
            pad.fill(T::from_decoded(planes.cb[src_base + src_x + exact - 1]));
        }

        let (copied, pad) = cr_dst[..copy_w].split_at_mut(exact);
        T::store_decoded(
            copied,
            &planes.cr[src_base + src_x..src_base + src_x + exact],
        );
        if !pad.is_empty() {
            pad.fill(T::from_decoded(planes.cr[src_base + src_x + exact - 1]));
        }
    }
    Ok(())
}

fn fill_native_grid_yuv<T: NativeGridSample>(
    decoder: &Decoder,
    rows: usize,
    ctx: &YuvGridCtx<'_>,
) -> Result<PlanarImage<T>, DecodeError> {
    let y_total = ctx
        .out_w
        .checked_mul(ctx.out_h)
        .ok_or_else(|| DecodeError::Bitstream("grid luma dimensions overflow usize".into()))?;
    let c_total = ctx
        .cw
        .checked_mul(ctx.ch)
        .ok_or_else(|| DecodeError::Bitstream("grid chroma dimensions overflow usize".into()))?;
    let mut y = try_vec![T::default(); y_total, "grid luma plane"];
    let mut cb = try_vec![T::default(); c_total, "grid Cb plane"];
    let mut cr = try_vec![T::default(); c_total, "grid Cr plane"];
    {
        let (cols, tile_w, tile_h) = (ctx.cols, ctx.tile_w, ctx.tile_h);
        let (tile_cw, tile_ch) = (ctx.tile_cw, ctx.tile_ch);
        let y_tiles = split_tile_segments(&mut y, ctx.out_w, tile_w, tile_h, cols, rows);
        let cb_tiles = split_tile_segments(&mut cb, ctx.cw, tile_cw, tile_ch, cols, rows);
        let cr_tiles = split_tile_segments(&mut cr, ctx.cw, tile_cw, tile_ch, cols, rows);
        let jobs: Vec<_> = y_tiles
            .into_iter()
            .zip(cb_tiles)
            .zip(cr_tiles)
            .map(|((y, cb), cr)| (y, cb, cr))
            .collect();
        for_each_job(
            Some(decoder.pool()),
            jobs,
            |tile_idx, (mut y, mut cb, mut cr)| {
                stitch_native_yuv_tile(ctx, tile_idx, &mut y, &mut cb, &mut cr)
            },
        )?;
    }

    Ok(PlanarImage {
        y: PlaneBuffer::tight(y, ctx.out_w, ctx.out_h),
        cb: ctx
            .has_chroma
            .then(|| PlaneBuffer::tight(cb, ctx.cw, ctx.ch)),
        cr: ctx
            .has_chroma
            .then(|| PlaneBuffer::tight(cr, ctx.cw, ctx.ch)),
    })
}

struct NativeGridImage {
    planes: YuvBuffer,
    bit_depth: BitDepth,
    chroma: ChromaFormat,
    vui_color: Cicp,
}

fn decode_native_grid_image(
    decoder: &Decoder,
    file: &[u8],
    grid: &heif::GridInfo,
) -> Result<NativeGridImage, DecodeError> {
    let out_w = grid.output_width as usize;
    let out_h = grid.output_height as usize;
    decoder.check_dims(out_w, out_h)?;
    if grid.tiles.is_empty() {
        return Err(DecodeError::Bitstream("grid has no tiles".into()));
    }
    let cols = grid.cols as usize;
    let rows = grid.rows as usize;
    let fallback_hvcc = grid
        .tiles
        .iter()
        .find(|tile| !tile.hvcc.is_empty())
        .map(|tile| tile.hvcc.clone())
        .unwrap_or_default();
    let hvcc = if grid.tiles[0].hvcc.is_empty() {
        &fallback_hvcc
    } else {
        &grid.tiles[0].hvcc
    };
    if hvcc.is_empty() {
        return Err(DecodeError::MissingBox("grid hvcC property"));
    }
    let params = GridParams::parse(hvcc)?;
    let sps = &params.sps;
    let chroma = sps.chroma;
    let bit_depth = match sps.bit_depth_luma {
        10 => BitDepth::Ten,
        12 => BitDepth::Twelve,
        _ => BitDepth::Eight,
    };
    let tile_w = sps.width.saturating_sub(sps.crop_left + sps.crop_right) as usize;
    let tile_h = sps.height.saturating_sub(sps.crop_top + sps.crop_bottom) as usize;
    let (tile_w, tile_h) = if tile_w != 0 && tile_h != 0 {
        (tile_w, tile_h)
    } else {
        (out_w.div_ceil(cols), out_h.div_ceil(rows))
    };
    let sub_w = chroma.sub_w();
    let sub_h = chroma.sub_h();
    let has_chroma = !chroma.is_monochrome();
    let (cw, ch) = if has_chroma {
        (out_w.div_ceil(sub_w), out_h.div_ceil(sub_h))
    } else {
        (0, 0)
    };
    let ctx = YuvGridCtx {
        file,
        exec: decoder.exec(),
        tiles: &grid.tiles,
        fallback_hvcc: &fallback_hvcc,
        params: Some(&params),
        cols,
        out_w,
        out_h,
        cw,
        ch,
        tile_w,
        tile_h,
        tile_cw: tile_w.div_ceil(sub_w),
        tile_ch: tile_h.div_ceil(sub_h),
        tile_crop_left: sps.crop_left as usize,
        tile_crop_top: sps.crop_top as usize,
        sub_w,
        sub_h,
        has_chroma,
    };
    let planes = if bit_depth == BitDepth::Eight {
        YuvBuffer::U8(fill_native_grid_yuv::<u8>(decoder, rows, &ctx)?)
    } else {
        YuvBuffer::U16(fill_native_grid_yuv::<u16>(decoder, rows, &ctx)?)
    };
    Ok(NativeGridImage {
        planes,
        bit_depth,
        chroma,
        vui_color: Cicp {
            primaries: Primaries::from_u8(sps.color_primaries),
            transfer: TransferFunction::from_u8(sps.transfer_characteristics),
            matrix: MatrixCoefficients::from_u8(sps.matrix_coefficients),
            full_range: sps.video_full_range,
        },
    })
}

/// Composite a tiled grid into a strided typed YUV frame. Grid output is
/// tightly packed because stitching writes directly into final-sized planes.
fn decode_grid_yuv(
    decoder: &Decoder,
    file: &[u8],
    grid: &heif::GridInfo,
    heif_file: &heif::HeifFile,
) -> Result<DecodedYuv, DecodeError> {
    let decoded = decode_native_grid_image(decoder, file, grid)?;
    let width = grid.output_width as usize;
    let height = grid.output_height as usize;
    let alpha = if decoder.decodes_alpha() {
        decode_alpha_plane_native(decoder, file, heif_file, width, height)?
    } else {
        None
    };
    let gain_map = if decoder.decodes_gain_map() {
        decode_gain_map_frame(decoder, file, heif_file)?
    } else {
        None
    };
    Ok(DecodedYuv {
        planes: decoded.planes,
        alpha,
        gain_map,
        bit_depth: decoded.bit_depth,
        chroma: decoded.chroma,
        color: coded_color_metadata(&heif_file.primary.color, decoded.vui_color),
        orientation: grid.orientation,
        clean_aperture: heif_file.primary.clap,
        pixel_aspect_ratio: heif_file.primary.pasp,
        exif: heif_file.exif.clone(),
    })
}

#[inline]
fn hvcc_nal_length_size(hvcc: &[u8]) -> Result<usize, DecodeError> {
    // HEVCDecoderConfigurationRecord.lengthSizeMinusOne occupies the low two
    // bits of byte 21; samples may therefore use 1, 2, 3, or 4-byte lengths.
    let length_size_minus_one = *hvcc
        .get(21)
        .ok_or_else(|| DecodeError::ParamSet("hvcC too short for NAL length size".into()))?
        & 0x03;
    Ok(length_size_minus_one as usize + 1)
}

#[inline]
fn read_length_prefixed_nal_size(
    sample: &[u8],
    pos: &mut usize,
    length_size: usize,
) -> Result<usize, DecodeError> {
    let end = pos
        .checked_add(length_size)
        .ok_or_else(|| DecodeError::Bitstream("NAL length offset overflows usize".into()))?;
    let bytes = sample
        .get(*pos..end)
        .ok_or_else(|| DecodeError::Bitstream("truncated HEIF NAL length prefix".into()))?;
    *pos = end;

    let mut size = 0usize;
    for &byte in bytes {
        size = size
            .checked_shl(8)
            .and_then(|v| v.checked_add(byte as usize))
            .ok_or_else(|| DecodeError::Bitstream("HEIF NAL length overflows usize".into()))?;
    }
    Ok(size)
}

fn configure_still_inter_state(
    decoder: &mut decode::FullDecoder<'_>,
    sps: &config::Sps,
    pps: &config::Pps,
    hdr: &decode::SliceHeader,
) -> Result<(), DecodeError> {
    if !(sps.curr_pic_ref_enabled && pps.curr_pic_ref_enabled) {
        return Ok(());
    }

    // HEVC image items are independently decodable, so an SCC still picture
    // has no preceding DPB references. CurrPic is nevertheless a real active
    // long-term entry in RefPicList0/1. The video driver installs this entry;
    // the old HEIF path left both lists empty, causing every IBC PU to miss the
    // current-picture path and fall back to mid-grey prediction.
    let current = dpb::RefEntry {
        _dpb_index: usize::MAX,
        poc: 0,
        long_term: true,
    };
    let empty_rps = dpb::RpsPocs {
        before: Vec::new(),
        after: Vec::new(),
        lt: Vec::new(),
    };
    let (list0, list1) = dpb::Dpb::new(1).build_ref_lists(
        &empty_rps,
        hdr.num_ref_idx_l0,
        hdr.num_ref_idx_l1,
        hdr.slice_type == inter::SLICE_B,
        Some(current),
        &hdr.list_mod_l0,
        &hdr.list_mod_l1,
    )?;
    decoder.set_inter_state(0, list0, list1, Vec::new());
    Ok(())
}

trait StillPictureOutput {
    type Planes;

    fn finish(
        decoder: &mut decode::FullDecoder<'_>,
        pool: Option<&threadpool::ThreadPool>,
    ) -> Result<Self::Planes, DecodeError>;
}

struct U16StillPicture;
struct NativeStillPicture;

impl StillPictureOutput for U16StillPicture {
    type Planes = yuv::YuvPlanes;

    #[inline]
    fn finish(
        decoder: &mut decode::FullDecoder<'_>,
        pool: Option<&threadpool::ThreadPool>,
    ) -> Result<Self::Planes, DecodeError> {
        decoder.finish_with(pool, pool)
    }
}

impl StillPictureOutput for NativeStillPicture {
    type Planes = yuv::NativeYuvPlanes;

    #[inline]
    fn finish(
        decoder: &mut decode::FullDecoder<'_>,
        pool: Option<&threadpool::ThreadPool>,
    ) -> Result<Self::Planes, DecodeError> {
        decoder.finish_native_with(pool, pool)
    }
}

/// The `hvcC` the tiles of a grid share, parsed once for the whole grid rather
/// than once per tile.
struct GridParams<'a> {
    hvcc: &'a [u8],
    sps: config::Sps,
    pps: config::Pps,
    /// `None` when the box is too short to carry the NAL length size; tiles
    /// then take the per-item path, which reports that.
    nal_length_size: Option<usize>,
}

impl<'a> GridParams<'a> {
    fn parse(hvcc: &'a [u8]) -> Result<Self, DecodeError> {
        let (sps, pps) = config::parse_hvcc_full(hvcc)?;
        Ok(Self {
            hvcc,
            sps,
            pps,
            nal_length_size: hvcc_nal_length_size(hvcc).ok(),
        })
    }
}

/// Decode a grid tile whose `hvcC` is `hvcc`, reusing the grid's parsed
/// parameter sets when the tile shares them. A tile with its own, different
/// `hvcC` takes the per-item path.
fn decode_grid_tile<O: StillPictureOutput>(
    params: Option<&GridParams<'_>>,
    sample: &[u8],
    hvcc: &[u8],
    exec: &exec::ExecContext,
) -> Result<(O::Planes, Cicp), DecodeError> {
    if let Some(params) = params
        && let Some(nal_length_size) = params.nal_length_size
        && hvcc == params.hvcc
    {
        return decode_hevc_item_with::<O>(
            sample,
            &params.sps,
            &params.pps,
            nal_length_size,
            exec,
            None,
        );
    }
    decode_hevc_item_as::<O>(sample, hvcc, exec, None)
}

fn decode_hevc_item_as<O: StillPictureOutput>(
    sample: &[u8],
    hvcc: &[u8],
    exec: &exec::ExecContext,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<(O::Planes, Cicp), DecodeError> {
    let (sps, pps) = config::parse_hvcc_full(hvcc)?;
    let nal_length_size = hvcc_nal_length_size(hvcc)?;
    decode_hevc_item_with::<O>(sample, &sps, &pps, nal_length_size, exec, pool)
}

fn decode_hevc_item_with<O: StillPictureOutput>(
    sample: &[u8],
    sps: &config::Sps,
    pps: &config::Pps,
    nal_length_size: usize,
    exec: &exec::ExecContext,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<(O::Planes, Cicp), DecodeError> {
    use decode::{FullDecoder, SliceHeader, parse_slice_header_full};

    struct StillSlice<'a> {
        source: &'a [u8],
        rbsp: std::borrow::Cow<'a, [u8]>,
        offsets: bitreader::RbspOffsetMap,
        hdr: SliceHeader,
    }

    let vui_color = Cicp {
        primaries: Primaries::from_u8(sps.color_primaries),
        transfer: TransferFunction::from_u8(sps.transfer_characteristics),
        matrix: MatrixCoefficients::from_u8(sps.matrix_coefficients),
        full_range: sps.video_full_range,
    };

    // Collect the complete access unit before decoding. Besides making malformed
    // length prefixes fail loudly, this lets us enforce the same WPP rule as the
    // video path: the whole-picture wavefront is valid only for one independent
    // slice segment.
    let mut slices = Vec::new();
    let mut pos = 0usize;
    while pos < sample.len() {
        let nlen = read_length_prefixed_nal_size(sample, &mut pos, nal_length_size)?;
        if nlen < 2 {
            return Err(DecodeError::Bitstream(
                "HEIF sample contains an undersized NAL unit".into(),
            ));
        }
        let end = pos
            .checked_add(nlen)
            .ok_or_else(|| DecodeError::Bitstream("NAL payload offset overflows usize".into()))?;
        let source = sample
            .get(pos..end)
            .ok_or_else(|| DecodeError::Bitstream("truncated HEIF NAL payload".into()))?;
        pos = end;

        let nal_type = (source[0] >> 1) & 0x3f;
        if nal_type > 31 {
            continue;
        }

        let (rbsp, offsets) = bitreader::unescape_rbsp_mapped(source);
        let hdr = parse_slice_header_full(&rbsp, sps, pps, nal_type)?;
        slices.push(StillSlice {
            source,
            rbsp,
            offsets,
            hdr,
        });
    }

    let first = slices
        .first()
        .ok_or_else(|| DecodeError::Bitstream("no VCL slice NAL found".into()))?;
    if !first.hdr.first_slice_in_pic || first.hdr.dependent_slice_segment {
        return Err(DecodeError::Bitstream(
            "HEIF item does not begin with an independent first slice".into(),
        ));
    }

    let first_cabac = &first.rbsp[first.hdr.cabac_offset.min(first.rbsp.len())..];
    let mut decoder = FullDecoder::new_with_exec(
        first_cabac,
        sps.clone(),
        pps.clone(),
        &first.hdr,
        exec.clone(),
    )?;
    configure_still_inter_state(&mut decoder, sps, pps, &first.hdr)?;

    let first_sub_starts: Vec<usize> = if first.hdr.entry_points.is_empty() {
        Vec::new()
    } else {
        wpp::substream_starts_rbsp_rel(
            &first.offsets,
            first.hdr.cabac_offset,
            &first.hdr.entry_points,
            first.rbsp.len(),
        )
    };

    // Match VideoDecoder: its row decoder currently supports only a single
    // whole-picture I-slice. Running it for the first segment of a multi-slice
    // HEIF item decodes past that segment and then decodes later segments again.
    let ran_wavefront = if slices.len() == 1 && first.hdr.slice_type == inter::SLICE_I {
        match pool {
            Some(p) => decoder.try_decode_wavefront(&first.rbsp, first.source, &first.hdr, p)?,
            None => false,
        }
    } else {
        false
    };
    // The segments of an intra picture are decoded at the same time, where
    // the picture allows that; this covers every segment of the picture.
    let ran_slices = match pool {
        Some(pool)
            if !ran_wavefront
                && pool.threads() > 1
                && slices
                    .iter()
                    .skip(1)
                    .all(|slice| !slice.hdr.first_slice_in_pic)
                && decode::may_decode_segments_in_parallel(
                    slices.iter().map(|slice| &slice.hdr),
                    pps,
                ) =>
        {
            let mut segments = Vec::with_capacity(slices.len());
            segments.push(decode::SliceSegment {
                hdr: &first.hdr,
                cabac: first_cabac,
                sub_starts: first_sub_starts.clone(),
            });
            for slice in slices.iter().skip(1) {
                let sub_starts = if slice.hdr.entry_points.is_empty() {
                    Vec::new()
                } else {
                    wpp::substream_starts_rbsp_rel(
                        &slice.offsets,
                        slice.hdr.cabac_offset,
                        &slice.hdr.entry_points,
                        slice.rbsp.len(),
                    )
                };
                segments.push(decode::SliceSegment {
                    hdr: &slice.hdr,
                    cabac: &slice.rbsp[slice.hdr.cabac_offset.min(slice.rbsp.len())..],
                    sub_starts,
                });
            }
            decoder.try_decode_segments_in_parallel(&segments, pool)?
        }
        _ => false,
    };
    if !ran_wavefront && !ran_slices {
        let starts = (!first_sub_starts.is_empty()).then_some(first_sub_starts.as_slice());
        decoder.decode_slice_ctx_with(first.hdr.slice_segment_address, starts, pool)?;
    }

    let later_segments = if ran_slices { &[][..] } else { &slices[1..] };
    for segment in later_segments {
        if segment.hdr.first_slice_in_pic {
            return Err(DecodeError::Bitstream(
                "HEIF image item contains more than one coded picture".into(),
            ));
        }
        if !segment.hdr.dependent_slice_segment {
            configure_still_inter_state(&mut decoder, sps, pps, &segment.hdr)?;
        }

        let sub_starts: Vec<usize> = if segment.hdr.entry_points.is_empty() {
            Vec::new()
        } else {
            wpp::substream_starts_rbsp_rel(
                &segment.offsets,
                segment.hdr.cabac_offset,
                &segment.hdr.entry_points,
                segment.rbsp.len(),
            )
        };
        let cabac = &segment.rbsp[segment.hdr.cabac_offset.min(segment.rbsp.len())..];
        decoder.decode_segment(cabac, &segment.hdr, &sub_starts, pool)?;
    }

    // Keep the still-image path bit-identical to VideoDecoder. The parallel
    // chroma deblock kernel is intentionally not selected there because it is
    // not yet bit-exact; SAO can remain parallel.
    Ok((O::finish(&mut decoder, pool)?, vui_color))
}

fn decode_hevc_item(
    sample: &[u8],
    hvcc: &[u8],
    exec: &exec::ExecContext,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<(yuv::YuvPlanes, Cicp), DecodeError> {
    decode_hevc_item_as::<U16StillPicture>(sample, hvcc, exec, pool)
}

fn decode_hevc_item_native(
    sample: &[u8],
    hvcc: &[u8],
    exec: &exec::ExecContext,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<(yuv::NativeYuvPlanes, Cicp), DecodeError> {
    decode_hevc_item_as::<NativeStillPicture>(sample, hvcc, exec, pool)
}

/// Decode a HEIF/HEIC file to display-ready pixels using a default [`Decoder`].
pub fn decode_heic(file: &[u8]) -> Result<DecodedImage, DecodeError> {
    Decoder::default().decode(file)
}

/// Decode a display-ready image with one explicit settings value. This creates
/// a decoder and worker pool for the call; reuse [`Decoder::from_settings`] for
/// a sequence of images.
pub fn decode_heic_with_settings(
    file: &[u8],
    settings: &HeicSettings,
) -> Result<DecodedImage, DecodeError> {
    Decoder::from_settings(*settings).decode(file)
}

pub(crate) fn decode_heic_with(
    decoder: &Decoder,
    file: &[u8],
) -> Result<DecodedImage, DecodeError> {
    decode_heic_impl(decoder, file, true)
}

fn decode_heic_impl(
    decoder: &Decoder,
    file: &[u8],
    decode_auxiliary_images: bool,
) -> Result<DecodedImage, DecodeError> {
    let heif = heif::parse(
        file,
        decoder.limits(),
        heif::HeifParseOptions {
            load_alpha: decode_auxiliary_images && decoder.decodes_alpha(),
            load_gain_map: decode_auxiliary_images && decoder.decodes_gain_map(),
        },
    )?;

    if let Some(grid) = &heif.grid {
        return decode_grid(decoder, file, grid, &heif, decode_auxiliary_images);
    }

    let start = heif.primary.data_offset as usize;
    let Some(end) = start.checked_add(heif.primary.data_length as usize) else {
        return Err(DecodeError::Bitstream(
            "image data offset/length overflows usize".into(),
        ));
    };
    if end > file.len() {
        return Err(DecodeError::Bitstream(
            "image data extends past file end".into(),
        ));
    }
    let (yuv_planes, vui_color) = decode_hevc_item(
        &file[start..end],
        &heif.primary.hvcc,
        decoder.exec(),
        Some(decoder.pool()),
    )?;
    let dw = heif.primary.display_w as usize;
    let dh = heif.primary.display_h as usize;
    decoder.check_dims(dw, dh)?;

    let color_enc = rgb_color_encoding(vui_color, &heif.primary.color);
    let crop = visible_crop_from_hvcc(&heif.primary.hvcc);
    let rgb = yuv::yuv_to_rgb_window_with_color_pool(
        &yuv_planes,
        dw,
        dh,
        crop.left,
        crop.top,
        &color_enc,
        Some(decoder.pool()),
    )?;

    let alpha = if decode_auxiliary_images && decoder.decodes_alpha() {
        decode_alpha_plane(decoder, file, &heif, dw, dh)?
    } else {
        None
    };
    let gain_map = if decode_auxiliary_images && decoder.decodes_gain_map() {
        decode_gain_map(decoder, file, &heif, true)?
    } else {
        None
    };

    let oriented = apply_orientation(
        dw as u32,
        dh as u32,
        rgb,
        alpha,
        heif.primary.orientation,
        Some(decoder.pool()),
    )?;

    Ok(DecodedImage {
        width: oriented.width,
        height: oriented.height,
        pixels: oriented.pixels,
        alpha: oriented.alpha,
        gain_map,
        bit_depth: yuv_planes.bit_depth,
        color: heif.primary.color,
        orientation: heif.primary.orientation,
        content_light_level: heif.primary.cll,
        clean_aperture: heif.primary.clap,
        pixel_aspect_ratio: heif.primary.pasp,
        exif: heif.exif,
    })
}

/// Immutable per-grid context shared by every band worker. Holding only shared
/// references keeps it `Sync`, so it can be borrowed across the thread pool.
struct GridCtx<'a> {
    file: &'a [u8],
    exec: &'a exec::ExecContext,
    tiles: &'a [heif::HeifItem],
    fallback_hvcc: &'a [u8],
    params: Option<&'a GridParams<'a>>,
    color_enc: &'a Cicp,
    cols: usize,
    out_w: usize,
    out_h: usize,
    /// Rotate while stitching: clockwise for `Some(true)`, counterclockwise
    /// for `Some(false)`. `None` leaves orientation to the full-frame path.
    rotate_cw: Option<bool>,
    tile_w: usize,
    tile_h: usize,
    tile_crop_left: usize,
    tile_crop_top: usize,
    channels: usize,
}

/// Each output row corresponds to one source column. Keep jobs in source
/// tile order, with their segments in destination row order. A clipped bottom
/// tile becomes the leftmost segment for a clockwise rotation.
fn split_rotated_tile_segments<T>(
    plane: &mut [T],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    channels: usize,
    clockwise: bool,
) -> Vec<Vec<&mut [T]>> {
    let cols = w.div_ceil(tw);
    let rows = h.div_ceil(th);
    let mut tiles: Vec<_> = (0..cols * rows)
        .map(|i| Vec::with_capacity(tw.min(w - (i % cols) * tw)))
        .collect();
    let span = th.min(h) * channels;
    for (oy, line) in plane.chunks_exact_mut(h * channels).enumerate() {
        if clockwise {
            let col = oy / tw;
            for (row, segment) in line.rchunks_mut(span).enumerate() {
                tiles[row * cols + col].push(segment);
            }
        } else {
            let col = (w - 1 - oy) / tw;
            for (row, segment) in line.chunks_mut(span).enumerate() {
                tiles[row * cols + col].push(segment);
            }
        }
    }
    tiles
}

/// Transpose a tightly packed, already clipped tile into its final position.
fn stitch_rotated<T: Copy, const C: usize>(src: &[T], rows: &mut [&mut [T]], clockwise: bool) {
    const BLOCK: usize = 32;
    let w = rows.len();
    let h = rows[0].len() / C;
    let src = &src.as_chunks::<C>().0[..w * h];
    for (band, lines) in rows.chunks_mut(BLOCK).enumerate() {
        for x in (0..h).step_by(BLOCK) {
            let end = (x + BLOCK).min(h);
            for (r, line) in lines.iter_mut().enumerate() {
                let oy = band * BLOCK + r;
                let dst = &mut line.as_chunks_mut::<C>().0[x..end];
                if clockwise {
                    for (i, pixel) in dst.iter_mut().enumerate() {
                        *pixel = src[(h - 1 - x - i) * w + oy];
                    }
                } else {
                    let sx = w - 1 - oy;
                    for (i, pixel) in dst.iter_mut().enumerate() {
                        *pixel = src[(x + i) * w + sx];
                    }
                }
            }
        }
    }
}

/// Decode grid tile `tile_idx`, convert it to RGB/luma and copy it into its
/// output scanline segments (see [`split_tile_segments`]). `pick` pulls the
/// matching-depth samples out of the per-tile buffer. `T` is `u8` (8-bit) or
/// `u16` (10/12-bit).
fn stitch_grid_tile<T: Copy>(
    ctx: &GridCtx<'_>,
    tile_idx: usize,
    out_rows: &mut [&mut [T]],
    pick: &(dyn Fn(&ImageBuffer) -> Option<&[T]> + Sync),
) -> Result<(), DecodeError> {
    // Nothing of this tile is visible: skip decoding it.
    if out_rows.is_empty() {
        return Ok(());
    }
    let Some(tile) = ctx.tiles.get(tile_idx) else {
        return Ok(());
    };
    let start = tile.data_offset as usize;
    let Some(end) = start.checked_add(tile.data_length as usize) else {
        return Ok(());
    };
    if end > ctx.file.len() {
        return Ok(());
    }
    let hvcc = if !tile.hvcc.is_empty() {
        &tile.hvcc
    } else {
        ctx.fallback_hvcc
    };
    if hvcc.is_empty() {
        return Ok(());
    }
    let Some((yuv, _)) = optional_auxiliary(decode_grid_tile::<U16StillPicture>(
        ctx.params,
        &ctx.file[start..end],
        hvcc,
        ctx.exec,
    ))?
    else {
        return Ok(());
    };

    // The rotated segments describe the visible tile with its axes swapped.
    // Clip before rotating so padding never reaches the top or left edge.
    let (tw, th) = if ctx.rotate_cw.is_some() {
        (out_rows.len(), out_rows[0].len() / ctx.channels)
    } else {
        (ctx.tile_w, ctx.tile_h)
    };
    let tile_buf = yuv::yuv_to_rgb_window_with_color_pool(
        &yuv,
        tw,
        th,
        ctx.tile_crop_left,
        ctx.tile_crop_top,
        ctx.color_enc,
        None,
    )?;
    let Some(src) = pick(&tile_buf) else {
        return Ok(());
    };
    if let Some(clockwise) = ctx.rotate_cw {
        if ctx.channels == 3 {
            stitch_rotated::<T, 3>(src, out_rows, clockwise);
        } else {
            stitch_rotated::<T, 1>(src, out_rows, clockwise);
        }
        return Ok(());
    }
    let src_stride = ctx.tile_w * ctx.channels;
    for (y, dst) in out_rows.iter_mut().enumerate() {
        let src_start = y * src_stride;
        dst.copy_from_slice(&src[src_start..src_start + dst.len()]);
    }
    Ok(())
}

/// Allocate the output plane and decode every grid tile into it, one pool job
/// per tile.
fn fill_grid_tiles<T: Copy + Default + Send>(
    decoder: &Decoder,
    total: usize,
    rows: usize,
    ctx: &GridCtx<'_>,
    pick: &(dyn Fn(&ImageBuffer) -> Option<&[T]> + Sync),
) -> Result<Vec<T>, DecodeError> {
    let mut output = try_vec![T::default(); total, "grid RGB output"];
    let tiles = if let Some(clockwise) = ctx.rotate_cw {
        split_rotated_tile_segments(
            &mut output,
            ctx.out_w,
            ctx.out_h,
            ctx.tile_w,
            ctx.tile_h,
            ctx.channels,
            clockwise,
        )
    } else {
        split_tile_segments(
            &mut output,
            ctx.out_w * ctx.channels,
            ctx.tile_w * ctx.channels,
            ctx.tile_h,
            ctx.cols,
            rows,
        )
    };
    for_each_job(Some(decoder.pool()), tiles, |tile_idx, mut out_rows| {
        stitch_grid_tile(ctx, tile_idx, &mut out_rows, pick)
    })?;
    Ok(output)
}

/// Decode a tiled (grid) HEIC: decode each tile independently then stitch.
fn decode_grid(
    decoder: &Decoder,
    file: &[u8],
    grid: &heif::GridInfo,
    heif_file: &heif::HeifFile,
    decode_auxiliary_images: bool,
) -> Result<DecodedImage, DecodeError> {
    let out_w = grid.output_width as usize;
    let out_h = grid.output_height as usize;
    if out_w == 0 || out_h == 0 || grid.tiles.is_empty() {
        return Err(DecodeError::Bitstream(
            "grid has zero size or no tiles".into(),
        ));
    }
    decoder.check_dims(out_w, out_h)?;

    let cols = grid.cols as usize;
    let rows = grid.rows as usize;

    // Apple HEIC sometimes doesn't per-associate hvcC via ipma; all tiles share
    // the same SPS/PPS so reusing the first non-empty one is correct.
    let fallback_hvcc: Vec<u8> = grid
        .tiles
        .iter()
        .find(|t| !t.hvcc.is_empty())
        .map(|t| t.hvcc.clone())
        .unwrap_or_default();

    // The tiles' shared parameter sets, parsed once for the whole grid.
    let hvcc_ref: &[u8] = if !grid.tiles[0].hvcc.is_empty() {
        &grid.tiles[0].hvcc
    } else {
        &fallback_hvcc
    };
    let params = GridParams::parse(hvcc_ref).ok();
    let grid_sps = params.as_ref().map(|params| &params.sps);

    // Priority: (1) SPS conformance window, (2) ispe (sanity-checked),
    // (3) infer from grid layout.
    let (tile_w, tile_h) = {
        let from_sps = grid_sps.and_then(|sps| {
            let w = sps.width.saturating_sub(sps.crop_left + sps.crop_right) as usize;
            let h = sps.height.saturating_sub(sps.crop_top + sps.crop_bottom) as usize;
            if w > 0 && h > 0 { Some((w, h)) } else { None }
        });

        from_sps
            .or_else(|| {
                let t = &grid.tiles[0];
                if t.display_w > 0 && t.display_h > 0 {
                    // Reject if ispe equals the full output size — means the tile
                    // accidentally inherited the grid's ispe property.
                    let same_as_output = t.display_w == grid.output_width
                        && t.display_h == grid.output_height
                        && (cols > 1 || rows > 1);
                    if !same_as_output {
                        Some((t.display_w as usize, t.display_h as usize))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .unwrap_or_else(|| {
                let tw = out_w.div_ceil(cols);
                let th = out_h.div_ceil(rows);
                (tw, th)
            })
    };

    if tile_w == 0 || tile_h == 0 {
        return Err(DecodeError::Bitstream(
            "cannot determine tile dimensions".into(),
        ));
    }

    let color_enc = {
        let vui_color = match grid_sps {
            Some(sps) => Cicp {
                primaries: Primaries::from_u8(sps.color_primaries),
                transfer: TransferFunction::from_u8(sps.transfer_characteristics),
                matrix: MatrixCoefficients::from_u8(sps.matrix_coefficients),
                full_range: sps.video_full_range,
            },
            None => Cicp::unspecified(),
        };
        rgb_color_encoding(vui_color, &heif_file.primary.color)
    };

    let bit_depth = grid_sps
        .map(|sps| match sps.bit_depth_luma {
            10 => BitDepth::Ten,
            12 => BitDepth::Twelve,
            _ => BitDepth::Eight,
        })
        .unwrap_or(BitDepth::Eight);

    let is_mono = grid_sps.is_some_and(|sps| sps.chroma.is_monochrome());

    let tile_crop = visible_crop_from_hvcc(hvcc_ref);

    let channels = if is_mono { 1 } else { 3 };
    // Only stitch directly into the rotated frame for a complete grid with
    // uniform tile geometry and sample layout. Each source column needs one
    // slice per tile row. For very shallow tiles these descriptors alone can
    // cost as much as the extra frame that this path would save.
    let bytes_per_pixel = channels * if bit_depth == BitDepth::Eight { 1 } else { 2 };
    let rotate_cw = (matches!(
        grid.orientation,
        Orientation::Rotate90 | Orientation::Rotate270
    ) && rows * size_of::<&mut [u8]>() < out_h.saturating_mul(bytes_per_pixel)
        && out_w.div_ceil(tile_w) == cols
        && out_h.div_ceil(tile_h) == rows
        && grid.tiles.len() == rows * cols
        && grid_sps.is_some()
        && grid
            .tiles
            .iter()
            .all(|t| t.hvcc.is_empty() || t.hvcc == hvcc_ref))
    .then_some(grid.orientation == Orientation::Rotate90);

    // Bundle everything a band needs so the (possibly parallel) worker closures
    // stay small and capture only a shared `&`.
    let ctx = GridCtx {
        file,
        exec: decoder.exec(),
        tiles: &grid.tiles,
        fallback_hvcc: &fallback_hvcc,
        params: params.as_ref(),
        color_enc: &color_enc,
        cols,
        out_w,
        out_h,
        rotate_cw,
        tile_w,
        tile_h,
        tile_crop_left: tile_crop.left,
        tile_crop_top: tile_crop.top,
        channels,
    };

    let primary = || -> Result<_, DecodeError> {
        let total = out_w * out_h * channels;
        let pixels = if bit_depth == BitDepth::Eight {
            let v = fill_grid_tiles::<u8>(decoder, total, rows, &ctx, &|b| match b {
                ImageBuffer::Rgb8(s) | ImageBuffer::Luma8(s) => Some(s.as_slice()),
                _ => None,
            })?;
            if is_mono {
                ImageBuffer::Luma8(v)
            } else {
                ImageBuffer::Rgb8(v)
            }
        } else {
            let v = fill_grid_tiles::<u16>(decoder, total, rows, &ctx, &|b| match b {
                ImageBuffer::Rgb16(s) | ImageBuffer::Luma16(s) => Some(s.as_slice()),
                _ => None,
            })?;
            if is_mono {
                ImageBuffer::Luma16(v)
            } else {
                ImageBuffer::Rgb16(v)
            }
        };
        let alpha = if decode_auxiliary_images && decoder.decodes_alpha() {
            decode_alpha_plane(decoder, file, heif_file, out_w, out_h)?
        } else {
            None
        };
        Ok((pixels, alpha))
    };

    // Let the same pool work on both grids. Join before orientation and
    // check the primary result first, just as in the serial path.
    let gain = heif_file
        .gain_map
        .as_ref()
        .filter(|_| decode_auxiliary_images && decoder.decodes_gain_map());
    let mut gain_map = Ok(None);
    let (out_buf, alpha) = if decoder.threads() > 1
        && gain.is_some_and(|g| matches!(g.image, heif::HeifImageSource::Grid(_)))
    {
        decoder.pool().scope(|scope| {
            scope.spawn(|| gain_map = decode_gain_map(decoder, file, heif_file, true));
            primary()
        })?
    } else {
        let image = primary()?;
        if gain.is_some() {
            gain_map = decode_gain_map(decoder, file, heif_file, true);
        }
        image
    };
    let gain_map = gain_map?;
    let oriented = if rotate_cw.is_some() {
        let alpha = alpha
            .map(|samples| {
                rotate_sample_buf(
                    samples,
                    grid.output_width,
                    grid.output_height,
                    grid.orientation,
                    Some(decoder.pool()),
                )
            })
            .transpose()?;
        OrientedImage {
            width: grid.output_height,
            height: grid.output_width,
            pixels: out_buf,
            alpha,
        }
    } else {
        apply_orientation(
            out_w as u32,
            out_h as u32,
            out_buf,
            alpha,
            grid.orientation,
            Some(decoder.pool()),
        )?
    };

    Ok(DecodedImage {
        width: oriented.width,
        height: oriented.height,
        pixels: oriented.pixels,
        alpha: oriented.alpha,
        gain_map,
        bit_depth,
        color: heif_file.primary.color.clone(),
        // Report the source orientation even when tiles were rotated during stitching.
        orientation: grid.orientation,
        content_light_level: heif_file.primary.cll,
        clean_aperture: heif_file.primary.clap,
        pixel_aspect_ratio: heif_file.primary.pasp,
        exif: heif_file.exif.clone(),
    })
}

/// Decode to display-ready packed 8-bit RGB using a default [`Decoder`].
/// Monochrome images are expanded to gray RGB. The returned buffer always has
/// exactly three bytes per pixel.
pub fn decode_heic_rgb8(file: &[u8]) -> Result<Rgb8Image, DecodeError> {
    Decoder::default().decode_rgb8(file)
}

/// Decode packed RGB8 with one explicit settings value. This output cannot
/// expose auxiliary planes, so alpha and gain-map payloads are never decoded.
pub fn decode_heic_rgb8_with_settings(
    file: &[u8],
    settings: &HeicSettings,
) -> Result<Rgb8Image, DecodeError> {
    Decoder::from_settings(*settings).decode_rgb8(file)
}

pub(crate) fn decode_heic_rgb8_with(
    decoder: &Decoder,
    file: &[u8],
) -> Result<Rgb8Image, DecodeError> {
    let img = decode_heic_impl(decoder, file, false)?;
    let shift = img.bit_depth.minus8();
    let pixels = match img.pixels {
        ImageBuffer::Rgb8(pixels) => pixels,
        ImageBuffer::Rgb16(samples) => {
            let mut pixels = try_vec![0u8; samples.len(), "RGB8 output"];
            for (dst, sample) in pixels.iter_mut().zip(samples) {
                *dst = (sample >> shift) as u8;
            }
            pixels
        }
        ImageBuffer::Luma8(samples) => {
            let len = samples.len().checked_mul(3).ok_or_else(|| {
                DecodeError::Bitstream("RGB8 output length overflows usize".into())
            })?;
            let mut pixels = try_vec![0u8; len, "RGB8 output"];
            for (luma, rgb) in samples.into_iter().zip(pixels.as_chunks_mut::<3>().0) {
                *rgb = [luma; 3];
            }
            pixels
        }
        ImageBuffer::Luma16(samples) => {
            let len = samples.len().checked_mul(3).ok_or_else(|| {
                DecodeError::Bitstream("RGB8 output length overflows usize".into())
            })?;
            let mut pixels = try_vec![0u8; len, "RGB8 output"];
            for (luma, rgb) in samples.into_iter().zip(pixels.as_chunks_mut::<3>().0) {
                *rgb = [(luma >> shift) as u8; 3];
            }
            pixels
        }
    };
    Ok(Rgb8Image {
        pixels,
        width: img.width,
        height: img.height,
    })
}

fn oriented_dimensions(width: u32, height: u32, orientation: Orientation) -> (u32, u32) {
    match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Transverse
        | Orientation::Transpose => (height, width),
        _ => (width, height),
    }
}

fn apply_orientation(
    width: u32,
    height: u32,
    pixels: ImageBuffer,
    alpha: Option<SampleBuf>,
    orientation: Orientation,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<OrientedImage, DecodeError> {
    let (oriented_width, oriented_height) = oriented_dimensions(width, height, orientation);
    let pixels = match pixels {
        ImageBuffer::Luma8(samples) => ImageBuffer::Luma8(rotate_luma(
            width as usize,
            height as usize,
            samples,
            orientation,
            pool,
        )?),
        ImageBuffer::Luma16(samples) => ImageBuffer::Luma16(rotate_luma(
            width as usize,
            height as usize,
            samples,
            orientation,
            pool,
        )?),
        ImageBuffer::Rgb8(samples) => ImageBuffer::Rgb8(rotate_buf(
            width as usize,
            height as usize,
            samples,
            orientation,
            pool,
        )?),
        ImageBuffer::Rgb16(samples) => ImageBuffer::Rgb16(rotate_buf(
            width as usize,
            height as usize,
            samples,
            orientation,
            pool,
        )?),
    };
    let alpha = alpha
        .map(|samples| rotate_sample_buf(samples, width, height, orientation, pool))
        .transpose()?;
    Ok(OrientedImage {
        width: oriented_width,
        height: oriented_height,
        pixels,
        alpha,
    })
}

/// Single-channel rotation for luma-only buffers.
fn rotate_luma<T: Copy + Default + Send + Sync>(
    w: usize,
    h: usize,
    pixels: Vec<T>,
    orientation: Orientation,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<Vec<T>, DecodeError> {
    rotate_pixels::<T, 1>(w, h, pixels, orientation, pool)
}

/// Three-channel interleaved rotation.
fn rotate_buf<T: Copy + Default + Send + Sync>(
    w: usize,
    h: usize,
    pixels: Vec<T>,
    orientation: Orientation,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<Vec<T>, DecodeError> {
    rotate_pixels::<T, 3>(w, h, pixels, orientation, pool)
}

/// Rotate or mirror a `w`×`h` image of `C` interleaved samples per pixel.
/// Normal and 180° reuse the allocation; the other orientations allocate
/// through `try_vec!`. The 90°/270° transposes, the only expensive cases, run
/// in bands of output rows on `pool`, each band walked in small square blocks
/// so the strided source reads stay in cache.
fn rotate_pixels<T: Copy + Default + Send + Sync, const C: usize>(
    w: usize,
    h: usize,
    mut pixels: Vec<T>,
    orientation: Orientation,
    pool: Option<&threadpool::ThreadPool>,
) -> Result<Vec<T>, DecodeError> {
    if w == 0 || h == 0 {
        return Ok(pixels);
    }
    match orientation {
        Orientation::Rotate180 => {
            pixels.as_chunks_mut::<C>().0.reverse();
            Ok(pixels)
        }
        Orientation::FlipH => {
            let mut out = try_vec![T::default(); pixels.len(), "oriented image"];
            for (src_row, dst_row) in pixels.chunks_exact(w * C).zip(out.chunks_exact_mut(w * C)) {
                for (src, dst) in src_row
                    .as_chunks::<C>()
                    .0
                    .iter()
                    .rev()
                    .zip(dst_row.as_chunks_mut::<C>().0.iter_mut())
                {
                    *dst = *src;
                }
            }
            Ok(out)
        }
        Orientation::FlipV => {
            let mut out = try_vec![T::default(); pixels.len(), "oriented image"];
            for (src_row, dst_row) in pixels
                .chunks_exact(w * C)
                .rev()
                .zip(out.chunks_exact_mut(w * C))
            {
                dst_row.copy_from_slice(src_row);
            }
            Ok(out)
        }
        Orientation::Rotate90 | Orientation::Rotate270 => {
            /// Output rows per pool job.
            const BAND: usize = 64;
            /// Side of the square block walked inside a band.
            const BLOCK: usize = 32;
            let clockwise = orientation == Orientation::Rotate90;
            let mut out = try_vec![T::default(); pixels.len(), "oriented image"];
            let src = &pixels.as_chunks::<C>().0[..w * h];
            // The output is `h` wide and `w` tall.
            let bands: Vec<&mut [[T; C]]> = out.as_chunks_mut::<C>().0[..w * h]
                .chunks_mut(BAND * h)
                .collect();
            for_each_job(pool, bands, |band_idx, band| {
                let oy0 = band_idx * BAND;
                let band_rows = band.len() / h;
                for ox0 in (0..h).step_by(BLOCK) {
                    let ox1 = (ox0 + BLOCK).min(h);
                    for (r, dst_row) in band.chunks_exact_mut(h).enumerate().take(band_rows) {
                        let oy = oy0 + r;
                        let dst = &mut dst_row[ox0..ox1];
                        if clockwise {
                            // 90° clockwise: out[oy][ox] = in[h - 1 - ox][oy].
                            for (i, d) in dst.iter_mut().enumerate() {
                                *d = src[(h - 1 - (ox0 + i)) * w + oy];
                            }
                        } else {
                            // 90° anti-clockwise: out[oy][ox] = in[ox][w - 1 - oy].
                            let sx = w - 1 - oy;
                            for (i, d) in dst.iter_mut().enumerate() {
                                *d = src[(ox0 + i) * w + sx];
                            }
                        }
                    }
                }
                Ok(())
            })?;
            Ok(out)
        }
        _ => Ok(pixels),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive per-pixel reference for the orientations `rotate_pixels` moves.
    fn rotate_reference<const C: usize>(
        w: usize,
        h: usize,
        src: &[u16],
        orientation: Orientation,
    ) -> Vec<u16> {
        let mut out = vec![0u16; src.len()];
        for row in 0..h {
            for col in 0..w {
                let dst = match orientation {
                    Orientation::FlipH => row * w + (w - 1 - col),
                    Orientation::Rotate180 => (h - 1 - row) * w + (w - 1 - col),
                    Orientation::FlipV => (h - 1 - row) * w + col,
                    Orientation::Rotate90 => col * h + (h - 1 - row),
                    Orientation::Rotate270 => (w - 1 - col) * h + row,
                    _ => row * w + col,
                };
                let s = (row * w + col) * C;
                out[dst * C..dst * C + C].copy_from_slice(&src[s..s + C]);
            }
        }
        out
    }

    fn check_grid_rotation<const C: usize>() {
        for (w, h, tw, th) in [
            (1usize, 1usize, 4usize, 7usize),
            (1, 14, 1, 5),
            (24, 1, 7, 1),
            (32, 64, 16, 32),
            (91, 135, 35, 65),
            (131, 107, 40, 53),
        ] {
            let src: Vec<u16> = (0..w * h * C).map(|i| i as u16).collect();
            for orientation in [Orientation::Rotate90, Orientation::Rotate270] {
                let cw = orientation == Orientation::Rotate90;
                let mut dst = vec![0; src.len()];
                let tiles = split_rotated_tile_segments(&mut dst, w, h, tw, th, C, cw);
                let cols = w.div_ceil(tw);
                for (i, mut lines) in tiles.into_iter().enumerate() {
                    let (x0, y0) = (i % cols * tw, i / cols * th);
                    let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                    let mut tile = Vec::new();
                    for y in y0..y1 {
                        tile.extend_from_slice(&src[(y * w + x0) * C..(y * w + x1) * C]);
                    }
                    assert_eq!(lines.len(), x1 - x0);
                    assert!(lines.iter().all(|r| r.len() == (y1 - y0) * C));
                    stitch_rotated::<u16, C>(&tile, &mut lines, cw);
                }
                assert_eq!(dst, rotate_reference::<C>(w, h, &src, orientation));
            }
        }
    }

    #[test]
    fn grid_rotation_matches_full_frame() {
        check_grid_rotation::<1>();
        check_grid_rotation::<3>();
    }

    #[test]
    fn tiled_gain_map_keeps_its_own_orientation_and_metadata() {
        // Two 16x16 monochrome IDRs, solid 64 and 192, encoded with x265 at
        // QP 0. The tiles share SPS/PPS and use one-byte NAL lengths.
        let mut hvcc = vec![0; 22];
        hvcc.extend_from_slice(&[
            2, 33, 0, 1, 0, 36, 66, 1, 1, 4, 8, 0, 0, 3, 0, 159, 248, 0, 0, 3, 0, 0, 30, 194, 33,
            22, 91, 170, 188, 46, 1, 0, 0, 3, 3, 232, 0, 0, 3, 3, 232, 8, 34, 0, 1, 0, 6, 68, 1,
            193, 113, 129, 18,
        ]);
        let file = [
            11, 40, 1, 172, 26, 224, 245, 99, 63, 217, 97, 188, 11, 40, 1, 172, 26, 224, 245, 92,
            95, 217, 97, 188,
        ];
        let tile = |item_id, data_offset| heif::HeifItem {
            item_id,
            data_offset,
            data_length: 12,
            hvcc: hvcc.clone(),
            display_w: 16,
            display_h: 16,
            color: ColorMetadata::default(),
            orientation: Orientation::Normal,
            cll: None,
            clap: None,
            pasp: None,
            _is_alpha: false,
        };
        let grid = |orientation| heif::GridInfo {
            rows: 1,
            cols: 2,
            output_width: 32,
            output_height: 16,
            tiles: vec![tile(1, 0), tile(2, 12)],
            orientation,
            color: ColorMetadata::default(),
        };
        let heif = heif::HeifFile {
            primary: tile(1, 0),
            grid: Some(grid(Orientation::Normal)),
            has_alpha: false,
            alpha: None,
            has_gain_map: true,
            gain_map: Some(heif::HeifGainMap {
                image: heif::HeifImageSource::Grid(grid(Orientation::Rotate90)),
                metadata: Some(vec![1, 2, 3]),
            }),
            exif: None,
        };
        let primary = heif.grid.as_ref().unwrap();
        for threads in [1, 2] {
            let decoder = Decoder::from_settings(HeicSettings::new().with_threads(threads));
            let image = decode_grid(&decoder, &file, primary, &heif, true).unwrap();
            assert_eq!((image.width, image.height), (32, 16));
            let pixels = image.pixels.as_u8().unwrap();
            assert!(pixels.chunks_exact(32).all(|row| row[0] < row[16]));
            let gain = image.gain_map.unwrap();
            assert_eq!((gain.width, gain.height), (16, 32));
            assert_eq!(gain.orientation, Orientation::Rotate90);
            assert_eq!(gain.metadata, Some(vec![1, 2, 3]));
            let y = gain.y.as_u8().unwrap();
            assert_eq!(y[..256], [64; 256]);
            assert_eq!(y[256..], [192; 256]);

            let plain = decode_grid(&decoder, &file, primary, &heif, false).unwrap();
            assert!(plain.gain_map.is_none());
            assert_eq!(plain.pixels.as_u8(), image.pixels.as_u8());
            let disabled = decoder.with_decode_gain_map(false);
            let plain = decode_grid(&disabled, &file, primary, &heif, true).unwrap();
            assert!(plain.gain_map.is_none());
        }
    }

    fn check_rotation<const C: usize>(pool: Option<&threadpool::ThreadPool>) {
        let orientations = [
            Orientation::Normal,
            Orientation::FlipH,
            Orientation::Rotate180,
            Orientation::FlipV,
            Orientation::Rotate90,
            Orientation::Rotate270,
        ];
        for (w, h) in [(1, 1), (1, 7), (7, 1), (33, 65), (130, 71)] {
            let src: Vec<u16> = (0..w * h * C).map(|i| i as u16).collect();
            for orientation in orientations {
                let expected = rotate_reference::<C>(w, h, &src, orientation);
                let got = rotate_pixels::<u16, C>(w, h, src.clone(), orientation, pool).unwrap();
                assert_eq!(got, expected, "{w}x{h} C={C} {orientation:?}");
            }
        }
    }

    #[test]
    fn rotate_pixels_matches_reference() {
        let pool = threadpool::ThreadPool::new(4);
        check_rotation::<1>(None);
        check_rotation::<3>(None);
        check_rotation::<1>(Some(&pool));
        check_rotation::<3>(Some(&pool));
    }

    #[test]
    fn vui_describes_the_planes_when_colr_is_icc_only() {
        // iPhone primary: ICC `colr` only; VUI says full-range BT.601, P3.
        let item = ColorMetadata {
            cicp: None,
            icc: Some(vec![1, 2, 3]),
        };
        let vui = Cicp {
            primaries: Primaries::Smpte432,
            transfer: TransferFunction::Srgb,
            matrix: MatrixCoefficients::Smpte170m,
            full_range: true,
        };
        let color = coded_color_metadata(&item, vui);
        assert_eq!(color.cicp, Some(vui));
        assert_eq!(color.icc, item.icc);
        // A VUI without a color description leaves the item's signalling.
        let color = coded_color_metadata(&item, Cicp::unspecified());
        assert_eq!(color.cicp, None);
    }

    #[test]
    fn rgb_color_encoding_priority() {
        let bt709_vui = Cicp {
            matrix: MatrixCoefficients::Bt709,
            full_range: false,
            ..Cicp::unspecified()
        };
        let nclx_unspecified = ColorMetadata::from_cicp(Cicp {
            full_range: true,
            ..Cicp::unspecified()
        });
        // A VUI with a matrix describes the coded samples and wins.
        assert_eq!(rgb_color_encoding(bt709_vui, &nclx_unspecified), bt709_vui);
        // Otherwise the item's nclx is used as-is (an unspecified matrix there
        // is converted as BT.601 by the YCbCr->RGB step).
        assert_eq!(
            rgb_color_encoding(Cicp::unspecified(), &nclx_unspecified),
            nclx_unspecified.cicp.unwrap()
        );
        // ICC-only or no `colr`: the MIAF default, full-range BT.601.
        for item in [
            ColorMetadata::default(),
            ColorMetadata::from_icc(vec![0; 4]),
        ] {
            let enc = rgb_color_encoding(Cicp::unspecified(), &item);
            assert_eq!(enc, Cicp::heif_default());
            assert_eq!(enc.matrix, MatrixCoefficients::Smpte170m);
            assert!(enc.full_range);
        }
    }
}

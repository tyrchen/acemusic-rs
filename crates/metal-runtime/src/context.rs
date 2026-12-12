//! Core `objc2-metal` wrappers: [`MetalContext`], [`MetalResidencySet`], [`MetalBuffer`],
//! [`BufferSlice`], [`ScratchArena`], [`CommandBatch`], and [`InflightBatch`] (`clade:DES-438`).

use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

use dashmap::DashMap;
use dispatch2::DispatchData;
use half::{bf16, f16};
use objc2::{rc::Retained, runtime::ProtocolObject, sel};
use objc2_foundation::{NSObjectProtocol, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLSize,
};

use crate::{EMBEDDED_METALLIB_METAL3, EMBEDDED_METALLIB_METAL4, MetalError, MetalResult};

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for half::bf16 {}
    impl Sealed for half::f16 {}
}

/// Sealed marker trait for plain-old-data GPU element types with no padding bytes.
pub trait PodElement: sealed::Sealed + Copy + Default + 'static {}

impl PodElement for i8 {}
impl PodElement for u8 {}
impl PodElement for u16 {}
impl PodElement for u32 {}
impl PodElement for u64 {}
impl PodElement for i32 {}
impl PodElement for i64 {}
impl PodElement for f32 {}
impl PodElement for bf16 {}
impl PodElement for f16 {}

/// Shared Metal GPU device, command queue, embedded AOT shader library, and pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: DashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    metallib_bytes: usize,
    supports_nax: bool,
    supports_residency_sets: bool,
}

impl std::fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name())
            .field("metallib_kb", &(self.metallib_bytes / 1024))
            .field("supports_nax", &self.supports_nax)
            .field("supports_residency_sets", &self.supports_residency_sets)
            .finish_non_exhaustive()
    }
}

// SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLLibrary` are thread-safe Apple Metal objects.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Initializes the default Apple Silicon Metal GPU device and loads the best compatible
    /// embedded `.metallib` (Metal 4 NAX on M5+/macOS 26+, portable Metal 3 on M1–M4/macOS 14.4+).
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new() -> MetalResult<Self> {
        Self::new_with_metal4_preference(true)
    }

    /// Initializes the default Metal GPU device forcing the portable Metal 3 shader library.
    ///
    /// Used for regression-testing the Metal 3 code paths on M5+ hosts.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new_metal3() -> MetalResult<Self> {
        Self::new_with_metal4_preference(false)
    }

    fn new_with_metal4_preference(allow_metal4: bool) -> MetalResult<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| MetalError::Init("failed to create MTLCommandQueue".to_owned()))?;

        let name = device.name().to_string();
        let prefer_metal4 = allow_metal4 && is_apple_m5_or_newer(&name);

        let (library, metallib_bytes) = Self::load_compatible_library(&device, prefer_metal4)?;

        let has_nax_fn = library
            .newFunctionWithName(&NSString::from_str("bf16_gemm_nax_32"))
            .is_some();
        let supports_nax = has_nax_fn && prefer_metal4;

        let supports_residency_sets = device
            .respondsToSelector(sel!(newResidencySetWithDescriptor:error:))
            && queue.respondsToSelector(sel!(addResidencySet:));

        Ok(Self {
            device,
            queue,
            library,
            pipelines: DashMap::new(),
            metallib_bytes,
            supports_nax,
            supports_residency_sets,
        })
    }

    fn load_compatible_library(
        device: &ProtocolObject<dyn MTLDevice>,
        prefer_metal4: bool,
    ) -> MetalResult<(Retained<ProtocolObject<dyn MTLLibrary>>, usize)> {
        if prefer_metal4 && let Some(m4_bytes) = EMBEDDED_METALLIB_METAL4 {
            let data = DispatchData::from_bytes(m4_bytes);
            if let Ok(lib) = device.newLibraryWithData_error(&data) {
                return Ok((lib, m4_bytes.len()));
            }
        }
        let data = DispatchData::from_bytes(EMBEDDED_METALLIB_METAL3);
        let lib = device.newLibraryWithData_error(&data).map_err(|e| {
            MetalError::Init(format!("failed to load embedded Metal 3 metallib: {e}"))
        })?;
        Ok((lib, EMBEDDED_METALLIB_METAL3.len()))
    }

    /// Human-readable GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Recommended maximum GPU working set in MiB.
    #[must_use]
    pub fn recommended_max_working_set_mib(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize() / (1024 * 1024)
    }

    /// Current GPU allocated bytes reported by `MTLDevice::currentAllocatedSize`.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// Embedded AOT `.metallib` size in bytes.
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        self.metallib_bytes
    }

    /// Whether Metal 4 NAX tensor matmul acceleration is active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Whether `MTLResidencySet` (macOS 15+) is available on this host.
    #[must_use]
    pub const fn supports_residency_sets(&self) -> bool {
        self.supports_residency_sets
    }

    /// Allocates a unified-memory `MTLBuffer` (`StorageModeShared`) of at least `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn alloc_buffer(&self, byte_len: usize) -> MetalResult<MetalBuffer> {
        let size = byte_len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError::Init(format!("failed to allocate {size}-byte MTLBuffer")))?;
        Ok(MetalBuffer {
            raw,
            byte_len: size,
        })
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `bytes`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if allocation or write fails.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> MetalResult<MetalBuffer> {
        let mut buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `slice` of [`PodElement`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if allocation or write fails.
    pub fn buffer_from_slice<T: PodElement>(&self, slice: &[T]) -> MetalResult<MetalBuffer> {
        let byte_len = std::mem::size_of_val(slice);
        let mut buf = self.alloc_buffer(byte_len)?;
        if byte_len > 0 {
            // SAFETY: `T: PodElement` has no uninitialized padding bytes.
            let src = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
            buf.write_bytes(0, src)?;
        }
        Ok(buf)
    }

    /// Creates a new [`MetalResidencySet`] (macOS 15+); degrades gracefully on macOS 14.x.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if set creation fails on a supported host.
    pub fn new_residency_set(&self, initial_capacity: usize) -> MetalResult<MetalResidencySet> {
        if !self.supports_residency_sets {
            return Ok(MetalResidencySet {
                set: None,
                queue: self.queue.clone(),
                attached: AtomicBool::new(false),
                requested: AtomicBool::new(false),
                total_bytes: 0,
            });
        }
        let desc = MTLResidencySetDescriptor::new();
        // SAFETY: `initial_capacity.max(16)` is a valid positive residency descriptor capacity.
        unsafe {
            desc.setInitialCapacity(initial_capacity.max(16));
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|e| MetalError::Init(format!("failed to create MTLResidencySet: {e}")))?;
        Ok(MetalResidencySet {
            set: Some(set),
            queue: self.queue.clone(),
            attached: AtomicBool::new(false),
            requested: AtomicBool::new(false),
            total_bytes: 0,
        })
    }

    /// Attaches a committed [`MetalResidencySet`] to the command queue (auto-detached on [`Drop`]).
    pub fn attach_residency_set(&self, residency: &MetalResidencySet) {
        if let Some(set) = &residency.set
            && !residency.attached.swap(true, Ordering::AcqRel)
        {
            self.queue.addResidencySet(set);
        }
    }

    /// Detaches a [`MetalResidencySet`] from the command queue.
    pub fn detach_residency_set(&self, residency: &MetalResidencySet) {
        if let Some(set) = &residency.set
            && residency.attached.swap(false, Ordering::AcqRel)
        {
            self.queue.removeResidencySet(set);
        }
    }

    /// Compiles and caches an `MTLComputePipelineState` for kernel `name`.
    ///
    /// # Errors
    /// Returns [`MetalError::MissingKernel`] or [`MetalError::Init`].
    pub fn pipeline(
        &self,
        name: &str,
    ) -> MetalResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        if let Some(existing) = self.pipelines.get(name) {
            return Ok(existing.value().clone());
        }
        let func = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| MetalError::MissingKernel(name.to_owned()))?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| MetalError::Init(format!("pipeline compile failed for '{name}': {e}")))?;
        self.pipelines.insert(name.to_owned(), pso.clone());
        Ok(pso)
    }

    /// Begins a [`CommandBatch`] encoding multiple compute dispatches into one `MTLCommandBuffer`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if command buffer or encoder creation fails.
    pub fn begin_batch(&self) -> MetalResult<CommandBatch> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Init("failed to create MTLCommandBuffer".to_owned()))?;
        let enc = cmd.computeCommandEncoder().ok_or_else(|| {
            MetalError::Init("failed to create MTLComputeCommandEncoder".to_owned())
        })?;
        Ok(CommandBatch {
            cmd,
            enc,
            ended: false,
        })
    }
}

/// Unified-memory Metal buffer wrapper with bounds-checked typed read/write helpers.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    byte_len: usize,
}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("byte_len", &self.byte_len)
            .finish_non_exhaustive()
    }
}

// SAFETY: `MTLBuffer` (`StorageModeShared`) is safe to send/share across threads when callers
// synchronize GPU completion before CPU reads/writes.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Total allocated size in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns a [`BufferSlice`] spanning the entire buffer.
    #[must_use]
    pub const fn as_slice(&self) -> BufferSlice<'_> {
        BufferSlice::whole(self)
    }

    /// Returns a checked sub-range [`BufferSlice`] starting at `byte_offset` with length
    /// `byte_len`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `byte_offset + byte_len > self.byte_len()`.
    pub fn subslice(&self, byte_offset: usize, byte_len: usize) -> MetalResult<BufferSlice<'_>> {
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| MetalError::Shape("subslice offset overflow".to_owned()))?;
        if end > self.byte_len {
            return Err(MetalError::Shape(format!(
                "subslice out of bounds: offset={byte_offset} len={byte_len} cap={}",
                self.byte_len
            )));
        }
        Ok(BufferSlice {
            buffer: self,
            offset: byte_offset,
            len: byte_len,
        })
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    pub(crate) fn as_mut_bytes(&mut self) -> &mut [u8] {
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `&mut self` guarantees exclusive CPU access; `raw` owns `self.byte_len` bytes.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.byte_len) }
    }

    /// Writes `bytes` at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds.
    pub fn write_bytes(&mut self, byte_offset: usize, bytes: &[u8]) -> MetalResult<()> {
        let end = byte_offset
            .checked_add(bytes.len())
            .ok_or_else(|| MetalError::Shape("write_bytes offset overflow".to_owned()))?;
        if end > self.byte_len {
            return Err(MetalError::Shape(format!(
                "write_bytes out of bounds: offset={byte_offset} len={} cap={}",
                bytes.len(),
                self.byte_len
            )));
        }
        let dst = self.as_mut_bytes();
        if let Some(target) = dst.get_mut(byte_offset..end) {
            target.copy_from_slice(bytes);
            Ok(())
        } else {
            Err(MetalError::Shape(
                "write_bytes slice out of range".to_owned(),
            ))
        }
    }

    /// Writes a typed slice of [`PodElement`] at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds.
    pub fn write_slice<T: PodElement>(
        &mut self,
        byte_offset: usize,
        slice: &[T],
    ) -> MetalResult<()> {
        let byte_len = std::mem::size_of_val(slice);
        // SAFETY: `T: PodElement` has no uninitialized padding bytes.
        let src = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) };
        self.write_bytes(byte_offset, src)
    }

    /// Copies `count` elements of `T` starting at `byte_offset` into a newly allocated `Vec<T>`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds.
    pub fn read_vec<T: PodElement>(&self, byte_offset: usize, count: usize) -> MetalResult<Vec<T>> {
        let byte_len = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("read_vec byte size overflow".to_owned()))?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| MetalError::Shape("read_vec offset overflow".to_owned()))?;
        if end > self.byte_len {
            return Err(MetalError::Shape(format!(
                "read_vec out of bounds: offset={byte_offset} bytes={byte_len} cap={}",
                self.byte_len
            )));
        }
        let mut out = vec![T::default(); count];
        if byte_len > 0 {
            let src_ptr = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: Bounds verified above; `T: PodElement` accepts any bit pattern.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(byte_offset),
                    out.as_mut_ptr().cast::<u8>(),
                    byte_len,
                );
            }
        }
        Ok(out)
    }
}

/// Borrowed view into a byte sub-range of a [`MetalBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    buffer: &'a MetalBuffer,
    offset: usize,
    len: usize,
}

impl<'a> BufferSlice<'a> {
    /// Creates a slice covering the entire buffer.
    #[must_use]
    pub const fn whole(buffer: &'a MetalBuffer) -> Self {
        Self {
            buffer,
            offset: 0,
            len: buffer.byte_len,
        }
    }

    /// Creates a checked sub-slice `[offset..offset + len]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds.
    pub fn new(buffer: &'a MetalBuffer, offset: usize, len: usize) -> MetalResult<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| MetalError::Shape("BufferSlice offset overflow".to_owned()))?;
        if end > buffer.byte_len {
            return Err(MetalError::Shape(format!(
                "BufferSlice out of bounds: offset={offset} len={len} cap={}",
                buffer.byte_len
            )));
        }
        Ok(Self {
            buffer,
            offset,
            len,
        })
    }

    /// Byte offset inside the underlying `MTLBuffer`.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Length in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.len
    }

    /// Creates a checked sub-slice `[rel_offset..rel_offset + len]` relative to this slice.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds of this slice.
    pub fn subslice(&self, rel_offset: usize, len: usize) -> MetalResult<Self> {
        let rel_end = rel_offset
            .checked_add(len)
            .ok_or_else(|| MetalError::Shape("BufferSlice::subslice overflow".to_owned()))?;
        if rel_end > self.len {
            return Err(MetalError::Shape(format!(
                "BufferSlice::subslice out of bounds: rel_offset={rel_offset} len={len} cap={}",
                self.len
            )));
        }
        Self::new(self.buffer, self.offset.saturating_add(rel_offset), len)
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        self.buffer.raw()
    }

    /// Reads `count` typed elements from the start of this slice.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `count * size_of::<T>() > self.len`.
    pub fn read_vec<T: PodElement>(&self, count: usize) -> MetalResult<Vec<T>> {
        let need = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("BufferSlice::read_vec overflow".to_owned()))?;
        if need > self.len {
            return Err(MetalError::Shape(format!(
                "BufferSlice::read_vec need={need} > slice_len={}",
                self.len
            )));
        }
        self.buffer.read_vec(self.offset, count)
    }
}

/// Manages GPU residency (`MTLResidencySet` on macOS 15+) for resident model weights.
pub struct MetalResidencySet {
    set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    attached: AtomicBool,
    requested: AtomicBool,
    total_bytes: usize,
}

impl std::fmt::Debug for MetalResidencySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalResidencySet")
            .field("active", &self.set.is_some())
            .field("total_mib", &(self.total_bytes / (1024 * 1024)))
            .finish_non_exhaustive()
    }
}

// SAFETY: `MTLResidencySet` operations are externally synchronized via `&mut self` / `AtomicBool`.
unsafe impl Send for MetalResidencySet {}
unsafe impl Sync for MetalResidencySet {}

impl MetalResidencySet {
    /// Registers a [`MetalBuffer`] to be pinned resident on the GPU.
    pub fn add_buffer(&mut self, buf: &MetalBuffer) {
        self.total_bytes = self.total_bytes.saturating_add(buf.byte_len());
        if let Some(set) = &self.set {
            let alloc: &ProtocolObject<dyn objc2_metal::MTLAllocation> =
                ProtocolObject::from_ref(&*buf.raw);
            set.addAllocation(alloc);
        }
    }

    /// Commits registered allocations and requests GPU residency.
    ///
    /// Takes `&mut self` to uphold exclusive access to `MTLResidencySet` mutation.
    pub fn commit_and_request(&mut self) {
        if let Some(set) = &self.set {
            set.commit();
            set.requestResidency();
            self.requested.store(true, Ordering::Release);
        }
    }

    /// Total bytes tracked by this residency set.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        if let Some(set) = &self.set {
            if self.attached.swap(false, Ordering::AcqRel) {
                self.queue.removeResidencySet(set);
            }
            if self.requested.swap(false, Ordering::AcqRel) {
                set.endResidency();
            }
        }
    }
}

/// Single-buffer 256-byte aligned bump allocator eliminating per-step `newBuffer` allocations.
pub struct ScratchArena {
    buffer: MetalBuffer,
    cursor: AtomicUsize,
}

impl std::fmt::Debug for ScratchArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScratchArena")
            .field("capacity_bytes", &self.buffer.byte_len())
            .field("used_bytes", &self.cursor.load(Ordering::Relaxed))
            .finish()
    }
}

impl ScratchArena {
    /// Allocates a new scratch arena rounded up to a 256-byte multiple in unified memory.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails or capacity overflows.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize) -> MetalResult<Self> {
        let rounded = capacity_bytes
            .max(256)
            .checked_add(255)
            .map(|v| v & !255)
            .ok_or_else(|| MetalError::Shape("ScratchArena capacity overflow".to_owned()))?;
        let buffer = ctx.alloc_buffer(rounded)?;
        Ok(Self {
            buffer,
            cursor: AtomicUsize::new(0),
        })
    }

    /// Resets the bump pointer back to 0 (caller must ensure prior GPU batches finished).
    pub fn reset(&self) {
        self.cursor.store(0, Ordering::Release);
    }

    /// Allocates a 256-byte aligned [`BufferSlice`] of `byte_len` bytes without poisoning the
    /// bump cursor on capacity exhaustion.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if capacity is exceeded.
    pub fn alloc(&self, byte_len: usize) -> MetalResult<BufferSlice<'_>> {
        let requested = byte_len.max(16);
        let aligned = requested
            .checked_add(255)
            .map(|v| v & !255)
            .ok_or_else(|| MetalError::Shape("ScratchArena alignment overflow".to_owned()))?;
        let cap = self.buffer.byte_len();

        let mut offset = self.cursor.load(Ordering::Acquire);
        loop {
            let end = offset
                .checked_add(aligned)
                .ok_or_else(|| MetalError::Shape("ScratchArena offset overflow".to_owned()))?;
            if end > cap {
                return Err(MetalError::Shape(format!(
                    "ScratchArena exhausted: requested {byte_len}B at offset {offset}B > cap \
                     {cap}B"
                )));
            }
            match self.cursor.compare_exchange_weak(
                offset,
                end,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return BufferSlice::new(&self.buffer, offset, requested),
                Err(actual) => offset = actual,
            }
        }
    }

    /// Allocates space for `count` elements of `T`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if capacity is exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> MetalResult<BufferSlice<'_>> {
        let byte_len = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("ScratchArena::alloc_elems overflow".to_owned()))?;
        self.alloc(byte_len)
    }

    /// Total capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.buffer.byte_len()
    }

    /// Currently consumed bytes.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.cursor.load(Ordering::Acquire)
    }
}

/// Handle to a committed asynchronous GPU command buffer for pipelined execution.
pub struct InflightBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl std::fmt::Debug for InflightBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InflightBatch").finish()
    }
}

impl InflightBatch {
    /// Blocks until the GPU finishes executing this command buffer and checks for errors.
    ///
    /// # Errors
    /// Returns [`MetalError::Execution`] if the command buffer reported an error.
    pub fn wait(self) -> MetalResult<()> {
        self.cmd.waitUntilCompleted();
        if self.cmd.status() == MTLCommandBufferStatus::Error {
            let msg = self
                .cmd
                .error()
                .map_or_else(|| "unknown Metal GPU error".to_owned(), |e| e.to_string());
            return Err(MetalError::Execution(msg));
        }
        Ok(())
    }
}

/// Single `MTLCommandBuffer` + `MTLComputeCommandEncoder` batch for low-overhead GPU dispatch.
pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    ended: bool,
}

impl std::fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandBatch")
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

impl CommandBatch {
    pub(crate) fn set_pipeline(&self, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.enc.setComputePipelineState(pso);
    }

    pub(crate) fn set_slice(&self, index: usize, slice: BufferSlice<'_>) {
        // SAFETY: `slice` borrows a valid `MTLBuffer` and verified byte offset.
        unsafe {
            self.enc
                .setBuffer_offset_atIndex(Some(slice.raw()), slice.offset(), index);
        }
    }

    pub(crate) fn set_buffer(&self, index: usize, buf: &MetalBuffer) {
        // SAFETY: `buf` owns a valid `MTLBuffer`.
        unsafe {
            self.enc.setBuffer_offset_atIndex(Some(buf.raw()), 0, index);
        }
    }

    pub(crate) fn set_bytes<T: PodElement>(&self, index: usize, val: &T) {
        const { assert!(std::mem::size_of::<T>() > 0 && std::mem::size_of::<T>() <= 4096) };
        let Some(ptr) = NonNull::new(std::ptr::from_ref(val).cast::<c_void>().cast_mut()) else {
            return;
        };
        // SAFETY: `T: PodElement` has no padding bytes and Metal copies `size_of::<T>()` bytes
        // immediately during the call.
        unsafe {
            self.enc
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    /// Inserts a device-memory barrier between dependent compute dispatches inside this encoder.
    pub fn memory_barrier(&self) {
        self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    pub(crate) fn dispatch_threadgroups(
        &self,
        threadgroups: (usize, usize, usize),
        threads_per_tg: (usize, usize, usize),
    ) {
        let grid = MTLSize {
            width: threadgroups.0,
            height: threadgroups.1,
            depth: threadgroups.2,
        };
        let tg = MTLSize {
            width: threads_per_tg.0,
            height: threads_per_tg.1,
            depth: threads_per_tg.2,
        };
        self.enc
            .dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    pub(crate) fn dispatch_threads(
        &self,
        threads: (usize, usize, usize),
        threads_per_tg: (usize, usize, usize),
    ) {
        let grid = MTLSize {
            width: threads.0,
            height: threads.1,
            depth: threads.2,
        };
        let tg = MTLSize {
            width: threads_per_tg.0,
            height: threads_per_tg.1,
            depth: threads_per_tg.2,
        };
        self.enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
    }

    /// Ends encoding and commits asynchronously without blocking the CPU thread.
    #[must_use]
    pub fn commit_async(mut self) -> InflightBatch {
        if !self.ended {
            self.enc.endEncoding();
            self.ended = true;
        }
        self.cmd.commit();
        InflightBatch {
            cmd: self.cmd.clone(),
        }
    }

    /// Ends encoding, commits to the GPU, and blocks until completion.
    ///
    /// # Errors
    /// Returns [`MetalError::Execution`] if the GPU encounters an execution error.
    pub fn commit_and_wait(self) -> MetalResult<()> {
        self.commit_async().wait()
    }
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        if !self.ended {
            self.enc.endEncoding();
            self.ended = true;
        }
    }
}

/// Parses Apple Silicon generation from GPU name (e.g. `"Apple M5 Pro"` -> `true`, `"Apple M4"` ->
/// `false`).
fn is_apple_m5_or_newer(device_name: &str) -> bool {
    for token in device_name.split_whitespace() {
        if let Some(rest) = token.strip_prefix('M')
            && let Ok(gen_num) = rest.parse::<u32>()
        {
            return gen_num >= 5;
        }
    }
    false
}

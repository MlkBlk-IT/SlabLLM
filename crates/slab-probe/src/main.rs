// AVX512-NVMe-Engine — Phase 1 Native Hardware Probe (Windows x64, zero external crates)
// Strictly read-only on target model files. Measures:
// - DDR4 RAM bandwidth (1T & 4T) + live system memory
// - Buffered vs FILE_FLAG_NO_BUFFERING sequential & random MoE expert block reads (256K/1M/4M/16M)
// - Async Overlapped I/O (Q=4, Q=8, Q=16)
// - Windows 11 IORING (CreateIoRing + BuildIoRingReadFile, Q=8, Q=16) via kernelbase.dll
// - 45s sustained read profile (thermal throttling detection)
// - Simultaneous D: + E: dual-drive async read scaling

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::env;
use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

type HANDLE = *mut core::ffi::c_void;
type HMODULE = *mut core::ffi::c_void;
type HIORING = *mut core::ffi::c_void;
type HRESULT = i32;
type BOOL = i32;
type DWORD = u32;
type ULONG_PTR = usize;

const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;
const GENERIC_READ: DWORD = 0x8000_0000;
const FILE_SHARE_READ: DWORD = 0x0000_0001;
const FILE_SHARE_WRITE: DWORD = 0x0000_0002;
const OPEN_EXISTING: DWORD = 3;
const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x0800_0000;
const FILE_FLAG_NO_BUFFERING: DWORD = 0x2000_0000;
const FILE_FLAG_OVERLAPPED: DWORD = 0x4000_0000;
const FILE_FLAG_RANDOM_ACCESS: DWORD = 0x1000_0000;
const MEM_COMMIT: DWORD = 0x1000;
const MEM_RESERVE: DWORD = 0x2000;
const MEM_RELEASE: DWORD = 0x8000;
const PAGE_READWRITE: DWORD = 0x04;
const ERROR_IO_PENDING: DWORD = 997;
const IO_TIMEOUT_MS: DWORD = 15_000;

#[repr(C)]
struct OVERLAPPED {
    Internal: ULONG_PTR,
    InternalHigh: ULONG_PTR,
    Offset: DWORD,
    OffsetHigh: DWORD,
    hEvent: HANDLE,
}

#[repr(C)]
struct MEMORYSTATUSEX {
    dwLength: DWORD,
    dwMemoryLoad: DWORD,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IORING_CREATE_FLAGS {
    Required: u32,
    Advisory: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IORING_CAPABILITIES {
    MaxVersion: u32,
    MaxSubmissionQueueSize: u32,
    MaxCompletionQueueSize: u32,
    FeatureFlags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IORING_HANDLE_REF {
    Kind: i32,
    _pad: u32,
    Handle: HANDLE,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IORING_BUFFER_REF {
    Kind: i32,
    _pad: u32,
    Address: *mut core::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IORING_CQE {
    UserData: usize,
    ResultCode: HRESULT,
    Information: usize,
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateFileW(
        lpFileName: *const u16,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: *mut core::ffi::c_void,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: HANDLE,
    ) -> HANDLE;
    fn CloseHandle(hObject: HANDLE) -> BOOL;
    fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *mut i64) -> BOOL;
    fn ReadFile(
        hFile: HANDLE,
        lpBuffer: *mut core::ffi::c_void,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: *mut DWORD,
        lpOverlapped: *mut OVERLAPPED,
    ) -> BOOL;
    fn GetOverlappedResult(
        hFile: HANDLE,
        lpOverlapped: *mut OVERLAPPED,
        lpNumberOfBytesTransferred: *mut DWORD,
        bWait: BOOL,
    ) -> BOOL;
    fn CreateEventW(
        lpEventAttributes: *mut core::ffi::c_void,
        bManualReset: BOOL,
        bInitialState: BOOL,
        lpName: *const u16,
    ) -> HANDLE;
    fn ResetEvent(hEvent: HANDLE) -> BOOL;
    fn WaitForMultipleObjects(
        nCount: DWORD,
        lpHandles: *const HANDLE,
        bWaitAll: BOOL,
        dwMilliseconds: DWORD,
    ) -> DWORD;
    fn GetLastError() -> DWORD;
    fn VirtualAlloc(
        lpAddress: *mut core::ffi::c_void,
        dwSize: usize,
        flAllocationType: DWORD,
        flProtect: DWORD,
    ) -> *mut core::ffi::c_void;
    fn VirtualFree(lpAddress: *mut core::ffi::c_void, dwSize: usize, dwFreeType: DWORD) -> BOOL;
    fn GlobalMemoryStatusEx(lpBuffer: *mut MEMORYSTATUSEX) -> BOOL;
    fn LoadLibraryW(lpLibFileName: *const u16) -> HMODULE;
    fn GetProcAddress(hModule: HMODULE, lpProcName: *const u8) -> *const core::ffi::c_void;
}

type FnQueryIoRingCapabilities = unsafe extern "system" fn(*mut IORING_CAPABILITIES) -> HRESULT;
type FnCreateIoRing =
    unsafe extern "system" fn(u32, IORING_CREATE_FLAGS, u32, u32, *mut HIORING) -> HRESULT;
type FnCloseIoRing = unsafe extern "system" fn(HIORING) -> HRESULT;
type FnBuildIoRingReadFile = unsafe extern "system" fn(
    HIORING,
    IORING_HANDLE_REF,
    IORING_BUFFER_REF,
    u32,
    u64,
    usize,
    u32,
) -> HRESULT;
type FnSubmitIoRing = unsafe extern "system" fn(HIORING, u32, u32, *mut u32) -> HRESULT;
type FnPopIoRingCompletion = unsafe extern "system" fn(HIORING, *mut IORING_CQE) -> HRESULT;

struct IoRingApi {
    query_caps: FnQueryIoRingCapabilities,
    create: FnCreateIoRing,
    close: FnCloseIoRing,
    build_read: FnBuildIoRingReadFile,
    submit: FnSubmitIoRing,
    pop_cqe: FnPopIoRingCompletion,
    caps: IORING_CAPABILITIES,
}

fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
}

unsafe fn load_ioring_api() -> Option<IoRingApi> {
    let mod_name = to_wide("kernelbase.dll");
    let hmod = LoadLibraryW(mod_name.as_ptr());
    if hmod.is_null() {
        return None;
    }
    let p_query = GetProcAddress(hmod, b"QueryIoRingCapabilities\0".as_ptr());
    let p_create = GetProcAddress(hmod, b"CreateIoRing\0".as_ptr());
    let p_close = GetProcAddress(hmod, b"CloseIoRing\0".as_ptr());
    let p_read = GetProcAddress(hmod, b"BuildIoRingReadFile\0".as_ptr());
    let p_submit = GetProcAddress(hmod, b"SubmitIoRing\0".as_ptr());
    let p_pop = GetProcAddress(hmod, b"PopIoRingCompletion\0".as_ptr());
    if p_query.is_null()
        || p_create.is_null()
        || p_close.is_null()
        || p_read.is_null()
        || p_submit.is_null()
        || p_pop.is_null()
    {
        return None;
    }
    let query_caps: FnQueryIoRingCapabilities = core::mem::transmute(p_query);
    let mut caps = IORING_CAPABILITIES {
        MaxVersion: 0,
        MaxSubmissionQueueSize: 0,
        MaxCompletionQueueSize: 0,
        FeatureFlags: 0,
    };
    if query_caps(&mut caps) < 0 {
        return None;
    }
    Some(IoRingApi {
        query_caps,
        create: core::mem::transmute(p_create),
        close: core::mem::transmute(p_close),
        build_read: core::mem::transmute(p_read),
        submit: core::mem::transmute(p_submit),
        pop_cqe: core::mem::transmute(p_pop),
        caps,
    })
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn alloc(size: usize) -> Result<Self, String> {
        let p = unsafe { VirtualAlloc(null_mut(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if p.is_null() {
            return Err(format!("VirtualAlloc({size}) failed"));
        }
        Ok(Self {
            ptr: p as *mut u8,
            len: size,
        })
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                VirtualFree(self.ptr as *mut core::ffi::c_void, 0, MEM_RELEASE);
            }
        }
    }
}

struct FileGuard(HANDLE);
impl Drop for FileGuard {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

fn open_ro(path: &str, flags: DWORD) -> Result<(FileGuard, u64), String> {
    let wide = to_wide(path);
    let h = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            null_mut(),
            OPEN_EXISTING,
            flags,
            null_mut(),
        )
    };
    if h == INVALID_HANDLE_VALUE || h.is_null() {
        let err = unsafe { GetLastError() };
        return Err(format!("CreateFileW({path}) failed err={err}"));
    }
    let mut sz: i64 = 0;
    if unsafe { GetFileSizeEx(h, &mut sz) } == 0 || sz <= 0 {
        unsafe { CloseHandle(h) };
        return Err(format!("GetFileSizeEx({path}) failed"));
    }
    Ok((FileGuard(h), sz as u64))
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Clone)]
struct IoMetric {
    mb_s: f64,
    p50_us: f64,
    p95_us: f64,
    bytes_read: u64,
    ops: usize,
    error: Option<String>,
}

impl IoMetric {
    fn err(msg: String) -> Self {
        Self {
            mb_s: 0.0,
            p50_us: 0.0,
            p95_us: 0.0,
            bytes_read: 0,
            ops: 0,
            error: Some(msg),
        }
    }
    fn to_json(&self) -> String {
        match &self.error {
            Some(e) => format!(
                "{{\"mb_s\":0.0,\"p50_us\":0.0,\"p95_us\":0.0,\"ops\":0,\"error\":\"{}\"}}",
                escape_json(e)
            ),
            None => format!(
                "{{\"mb_s\":{:.2},\"p50_us\":{:.1},\"p95_us\":{:.1},\"bytes_read\":{},\"ops\":{}}}",
                self.mb_s, self.p50_us, self.p95_us, self.bytes_read, self.ops
            ),
        }
    }
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn bench_seq(path: &str, flags: DWORD, block_size: usize, target_bytes: u64) -> IoMetric {
    let (fg, fsize) = match open_ro(path, flags) {
        Ok(v) => v,
        Err(e) => return IoMetric::err(e),
    };
    let buf = match AlignedBuf::alloc(block_size) {
        Ok(b) => b,
        Err(e) => return IoMetric::err(e),
    };
    let max_offset = (fsize / 4096) * 4096;
    if max_offset < block_size as u64 {
        return IoMetric::err("File smaller than block_size".into());
    }
    let max_reads = (target_bytes / block_size as u64).max(1) as usize;
    let mut lats = Vec::with_capacity(max_reads);
    let mut total: u64 = 0;
    let mut offset: u64 = 0;
    let t_all = Instant::now();
    for _ in 0..max_reads {
        if offset + block_size as u64 > max_offset {
            offset = 0;
        }
        let mut ov = OVERLAPPED {
            Internal: 0,
            InternalHigh: 0,
            Offset: (offset & 0xFFFF_FFFF) as DWORD,
            OffsetHigh: (offset >> 32) as DWORD,
            hEvent: null_mut(),
        };
        let mut got: DWORD = 0;
        let t0 = Instant::now();
        let ok = unsafe {
            ReadFile(
                fg.0,
                buf.ptr as *mut core::ffi::c_void,
                block_size as DWORD,
                &mut got,
                &mut ov,
            )
        };
        let dt_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if ok == 0 || got == 0 {
            let err = unsafe { GetLastError() };
            return IoMetric::err(format!("ReadFile seq failed err={err}"));
        }
        lats.push(dt_us);
        total += got as u64;
        offset += block_size as u64;
    }
    let sec = t_all.elapsed().as_secs_f64().max(1e-6);
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    IoMetric {
        mb_s: (total as f64 / (1024.0 * 1024.0)) / sec,
        p50_us: percentile(&lats, 0.50),
        p95_us: percentile(&lats, 0.95),
        bytes_read: total,
        ops: lats.len(),
        error: None,
    }
}

fn bench_rand_nobuf(path: &str, block_size: usize, ops: usize) -> IoMetric {
    let (fg, fsize) = match open_ro(path, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS) {
        Ok(v) => v,
        Err(e) => return IoMetric::err(e),
    };
    let buf = match AlignedBuf::alloc(block_size) {
        Ok(b) => b,
        Err(e) => return IoMetric::err(e),
    };
    let usable = (fsize / 4096) * 4096;
    if usable <= block_size as u64 {
        return IoMetric::err("File too small for random read".into());
    }
    let max_slot = (usable - block_size as u64) / 4096;
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15 ^ (block_size as u64));
    let mut lats = Vec::with_capacity(ops);
    let mut total: u64 = 0;
    let t_all = Instant::now();
    for _ in 0..ops {
        let off = (rng.next() % max_slot.max(1)) * 4096;
        let mut ov = OVERLAPPED {
            Internal: 0,
            InternalHigh: 0,
            Offset: (off & 0xFFFF_FFFF) as DWORD,
            OffsetHigh: (off >> 32) as DWORD,
            hEvent: null_mut(),
        };
        let mut got: DWORD = 0;
        let t0 = Instant::now();
        let ok = unsafe {
            ReadFile(
                fg.0,
                buf.ptr as *mut core::ffi::c_void,
                block_size as DWORD,
                &mut got,
                &mut ov,
            )
        };
        let dt_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if ok == 0 || got == 0 {
            let err = unsafe { GetLastError() };
            return IoMetric::err(format!("ReadFile rand failed err={err}"));
        }
        lats.push(dt_us);
        total += got as u64;
    }
    let sec = t_all.elapsed().as_secs_f64().max(1e-6);
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    IoMetric {
        mb_s: (total as f64 / (1024.0 * 1024.0)) / sec,
        p50_us: percentile(&lats, 0.50),
        p95_us: percentile(&lats, 0.95),
        bytes_read: total,
        ops: lats.len(),
        error: None,
    }
}

fn bench_overlapped_async(
    path: &str,
    block_size: usize,
    q_depth: usize,
    total_ops: usize,
    max_duration: Option<Duration>,
) -> IoMetric {
    let (fg, fsize) = match open_ro(path, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) {
        Ok(v) => v,
        Err(e) => return IoMetric::err(e),
    };
    let usable = (fsize / 4096) * 4096;
    if usable <= block_size as u64 {
        return IoMetric::err("File too small for overlapped".into());
    }
    let max_slot = (usable - block_size as u64) / 4096;
    let q = q_depth.clamp(1, 32);

    let mut bufs = Vec::with_capacity(q);
    let mut events = Vec::with_capacity(q);
    let mut ovs: Vec<Box<OVERLAPPED>> = Vec::with_capacity(q);
    let mut starts = vec![Instant::now(); q];

    for _ in 0..q {
        match AlignedBuf::alloc(block_size) {
            Ok(b) => bufs.push(b),
            Err(e) => return IoMetric::err(e),
        }
        let ev = unsafe { CreateEventW(null_mut(), 1, 0, null()) };
        if ev.is_null() {
            return IoMetric::err("CreateEventW failed".into());
        }
        events.push(ev);
        ovs.push(Box::new(OVERLAPPED {
            Internal: 0,
            InternalHigh: 0,
            Offset: 0,
            OffsetHigh: 0,
            hEvent: ev,
        }));
    }

    let mut rng = XorShift64(0xA5A5_1234_5678_9ABC ^ (q as u64));
    let mut submitted = 0usize;
    let mut completed = 0usize;
    let mut in_flight = vec![false; q];
    let mut lats = Vec::with_capacity(total_ops.min(4096));
    let mut total_bytes: u64 = 0;

    let t_all = Instant::now();

    let submit_slot = |idx: usize,
                       rng: &mut XorShift64,
                       ovs: &mut [Box<OVERLAPPED>],
                       bufs: &[AlignedBuf],
                       starts: &mut [Instant],
                       in_flight: &mut [bool],
                       completed: &mut usize,
                       total_bytes: &mut u64,
                       lats: &mut Vec<f64>|
     -> Result<(), String> {
        let off = (rng.next() % max_slot.max(1)) * 4096;
        unsafe { ResetEvent(ovs[idx].hEvent) };
        ovs[idx].Internal = 0;
        ovs[idx].InternalHigh = 0;
        ovs[idx].Offset = (off & 0xFFFF_FFFF) as DWORD;
        ovs[idx].OffsetHigh = (off >> 32) as DWORD;
        starts[idx] = Instant::now();
        let mut got_now: DWORD = 0;
        let ok = unsafe {
            ReadFile(
                fg.0,
                bufs[idx].ptr as *mut core::ffi::c_void,
                block_size as DWORD,
                &mut got_now,
                &mut *ovs[idx],
            )
        };
        if ok != 0 {
            let dt_us = starts[idx].elapsed().as_secs_f64() * 1_000_000.0;
            *completed += 1;
            *total_bytes += got_now as u64;
            if lats.len() < 4096 {
                lats.push(dt_us);
            }
            in_flight[idx] = false;
            return Ok(());
        }
        let err = unsafe { GetLastError() };
        if err != ERROR_IO_PENDING {
            return Err(format!("Overlapped ReadFile err={err}"));
        }
        in_flight[idx] = true;
        Ok(())
    };

    for i in 0..q {
        if submitted >= total_ops {
            break;
        }
        submitted += 1;
        if let Err(e) = submit_slot(
            i,
            &mut rng,
            &mut ovs,
            &bufs,
            &mut starts,
            &mut in_flight,
            &mut completed,
            &mut total_bytes,
            &mut lats,
        ) {
            for ev in events {
                unsafe { CloseHandle(ev) };
            }
            return IoMetric::err(e);
        }
    }

    while completed < submitted || (max_duration.is_some() && t_all.elapsed() < max_duration.unwrap()) {
        // Refill any idle slot if more ops remain
        let mut launched_any = false;
        for i in 0..q {
            if !in_flight[i] {
                let keep_going = match max_duration {
                    Some(d) => t_all.elapsed() < d,
                    None => submitted < total_ops,
                };
                if keep_going {
                    submitted += 1;
                    if let Err(e) = submit_slot(
                        i,
                        &mut rng,
                        &mut ovs,
                        &bufs,
                        &mut starts,
                        &mut in_flight,
                        &mut completed,
                        &mut total_bytes,
                        &mut lats,
                    ) {
                        for ev in events {
                            unsafe { CloseHandle(ev) };
                        }
                        return IoMetric::err(e);
                    }
                    launched_any = true;
                }
            }
        }
        let mut active_events = Vec::with_capacity(q);
        let mut active_slots = Vec::with_capacity(q);
        for i in 0..q {
            if in_flight[i] {
                active_events.push(events[i]);
                active_slots.push(i);
            }
        }
        if active_events.is_empty() {
            if !launched_any {
                break;
            }
            continue;
        }
        let wait = unsafe {
            WaitForMultipleObjects(
                active_events.len() as DWORD,
                active_events.as_ptr(),
                0,
                IO_TIMEOUT_MS,
            )
        };
        if wait >= active_events.len() as DWORD {
            for ev in events {
                unsafe { CloseHandle(ev) };
            }
            return IoMetric::err(format!("WaitForMultipleObjects timeout/err wait={wait}"));
        }
        let slot = active_slots[wait as usize];
        let mut got: DWORD = 0;
        let ok = unsafe { GetOverlappedResult(fg.0, &mut *ovs[slot], &mut got, 1) };
        let dt_us = starts[slot].elapsed().as_secs_f64() * 1_000_000.0;
        in_flight[slot] = false;
        completed += 1;
        if ok == 0 || got == 0 {
            let err = unsafe { GetLastError() };
            for ev in events {
                unsafe { CloseHandle(ev) };
            }
            return IoMetric::err(format!("GetOverlappedResult err={err}"));
        }
        if lats.len() < 4096 {
            lats.push(dt_us);
        }
        total_bytes += got as u64;
    }

    for ev in events {
        unsafe { CloseHandle(ev) };
    }
    let sec = t_all.elapsed().as_secs_f64().max(1e-6);
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    IoMetric {
        mb_s: (total_bytes as f64 / (1024.0 * 1024.0)) / sec,
        p50_us: percentile(&lats, 0.50),
        p95_us: percentile(&lats, 0.95),
        bytes_read: total_bytes,
        ops: completed,
        error: None,
    }
}

fn bench_ioring(api: &IoRingApi, path: &str, block_size: usize, q_depth: usize, total_ops: usize) -> IoMetric {
    let (fg, fsize) = match open_ro(path, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) {
        Ok(v) => v,
        Err(e) => return IoMetric::err(e),
    };
    let usable = (fsize / 4096) * 4096;
    if usable <= block_size as u64 {
        return IoMetric::err("File too small for IORING".into());
    }
    let max_slot = (usable - block_size as u64) / 4096;
    let q = q_depth.clamp(1, 32);

    let mut ring: HIORING = null_mut();
    let flags = IORING_CREATE_FLAGS {
        Required: 0,
        Advisory: 0,
    };
    let version = api.caps.MaxVersion;
    let hr = unsafe { (api.create)(version, flags, (q * 2) as u32, (q * 4) as u32, &mut ring) };
    if hr < 0 || ring.is_null() {
        return IoMetric::err(format!("CreateIoRing(v={version}) failed hr=0x{:08x}", hr as u32));
    }

    let mut bufs = Vec::with_capacity(q);
    for _ in 0..q {
        match AlignedBuf::alloc(block_size) {
            Ok(b) => bufs.push(b),
            Err(e) => {
                unsafe { (api.close)(ring) };
                return IoMetric::err(e);
            }
        }
    }

    let mut rng = XorShift64(0x1357_2468_ACE0_BDF1 ^ (q as u64));
    let mut starts = vec![Instant::now(); q];
    let mut lats = Vec::with_capacity(total_ops);
    let mut total_bytes: u64 = 0;
    let mut done = 0usize;

    let href = IORING_HANDLE_REF {
        Kind: 0, // IORING_REF_RAW
        _pad: 0,
        Handle: fg.0,
    };

    let t_all = Instant::now();
    while done < total_ops {
        let batch = (total_ops - done).min(q);
        for slot in 0..batch {
            let off = (rng.next() % max_slot.max(1)) * 4096;
            let bref = IORING_BUFFER_REF {
                Kind: 0, // IORING_REF_RAW
                _pad: 0,
                Address: bufs[slot].ptr as *mut core::ffi::c_void,
            };
            starts[slot] = Instant::now();
            let hr_b = unsafe {
                (api.build_read)(
                    ring,
                    href,
                    bref,
                    block_size as u32,
                    off,
                    slot,
                    0,
                )
            };
            if hr_b < 0 {
                unsafe { (api.close)(ring) };
                return IoMetric::err(format!("BuildIoRingReadFile hr=0x{:08x}", hr_b as u32));
            }
        }
        let mut sub: u32 = 0;
        let hr_s = unsafe { (api.submit)(ring, batch as u32, IO_TIMEOUT_MS, &mut sub) };
        if hr_s < 0 {
            unsafe { (api.close)(ring) };
            return IoMetric::err(format!("SubmitIoRing hr=0x{:08x}", hr_s as u32));
        }
        for _ in 0..batch {
            let mut cqe = IORING_CQE {
                UserData: 0,
                ResultCode: 0,
                Information: 0,
            };
            let hr_p = unsafe { (api.pop_cqe)(ring, &mut cqe) };
            if hr_p < 0 || cqe.ResultCode < 0 {
                unsafe { (api.close)(ring) };
                return IoMetric::err(format!(
                    "PopIoRingCompletion hr=0x{:08x} res=0x{:08x}",
                    hr_p as u32, cqe.ResultCode as u32
                ));
            }
            let slot = cqe.UserData.min(q - 1);
            lats.push(starts[slot].elapsed().as_secs_f64() * 1_000_000.0);
            total_bytes += cqe.Information as u64;
            done += 1;
        }
    }

    unsafe { (api.close)(ring) };
    let sec = t_all.elapsed().as_secs_f64().max(1e-6);
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    IoMetric {
        mb_s: (total_bytes as f64 / (1024.0 * 1024.0)) / sec,
        p50_us: percentile(&lats, 0.50),
        p95_us: percentile(&lats, 0.95),
        bytes_read: total_bytes,
        ops: done,
        error: None,
    }
}

fn bench_sustained(path: &str, duration_sec: u64, window_sec: u64) -> Vec<f64> {
    let block_size = 4 * 1024 * 1024;
    let (fg, fsize) = match open_ro(path, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN) {
        Ok(v) => v,
        Err(_) => return vec![],
    };
    let buf = match AlignedBuf::alloc(block_size) {
        Ok(b) => b,
        Err(_) => return vec![],
    };
    let max_offset = (fsize / 4096) * 4096;
    if max_offset < block_size as u64 {
        return vec![];
    }
    let mut windows = Vec::new();
    let mut offset: u64 = 0;
    let t_total = Instant::now();
    while t_total.elapsed().as_secs() < duration_sec {
        let t_win = Instant::now();
        let mut win_bytes: u64 = 0;
        while t_win.elapsed().as_secs() < window_sec && t_total.elapsed().as_secs() < duration_sec {
            if offset + block_size as u64 > max_offset {
                offset = 0;
            }
            let mut ov = OVERLAPPED {
                Internal: 0,
                InternalHigh: 0,
                Offset: (offset & 0xFFFF_FFFF) as DWORD,
                OffsetHigh: (offset >> 32) as DWORD,
                hEvent: null_mut(),
            };
            let mut got: DWORD = 0;
            let ok = unsafe {
                ReadFile(
                    fg.0,
                    buf.ptr as *mut core::ffi::c_void,
                    block_size as DWORD,
                    &mut got,
                    &mut ov,
                )
            };
            if ok == 0 || got == 0 {
                break;
            }
            win_bytes += got as u64;
            offset += block_size as u64;
        }
        let sec = t_win.elapsed().as_secs_f64().max(1e-6);
        windows.push(((win_bytes as f64 / (1024.0 * 1024.0)) / sec * 100.0).round() / 100.0);
    }
    windows
}

fn bench_ram_bandwidth(buf_mb: usize, threads: usize, passes: usize) -> (f64, u64) {
    let bytes = buf_mb * 1024 * 1024;
    let buf = match AlignedBuf::alloc(bytes) {
        Ok(b) => Arc::new(b),
        Err(_) => return (0.0, 0),
    };
    // Initialize every page so physical RAM is actually mapped (not zero-page copy-on-read)
    unsafe {
        let slice = core::slice::from_raw_parts_mut(buf.ptr as *mut u64, bytes / 8);
        let mut i = 0;
        while i < slice.len() {
            slice[i] = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
            i += 512; // touch every 4KB page
        }
    }
    let sink = Arc::new(AtomicU64::new(0));
    let n_u64 = bytes / 8;
    let chunk = n_u64 / threads.max(1);
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads.max(1) {
        let b = Arc::clone(&buf);
        let s = Arc::clone(&sink);
        let start = tid * chunk;
        let end = if tid + 1 == threads { n_u64 } else { start + chunk };
        handles.push(thread::spawn(move || {
            let slice = unsafe { core::slice::from_raw_parts(b.ptr as *const u64, n_u64) };
            let mut acc0: u64 = 0;
            let mut acc1: u64 = 0;
            let mut acc2: u64 = 0;
            let mut acc3: u64 = 0;
            for _ in 0..passes {
                let mut i = start;
                let lim = end & !3;
                while i < lim {
                    unsafe {
                        acc0 = acc0.wrapping_add(*slice.get_unchecked(i));
                        acc1 = acc1.wrapping_add(*slice.get_unchecked(i + 1));
                        acc2 = acc2.wrapping_add(*slice.get_unchecked(i + 2));
                        acc3 = acc3.wrapping_add(*slice.get_unchecked(i + 3));
                    }
                    i += 4;
                }
            }
            s.fetch_add(acc0 ^ acc1 ^ acc2 ^ acc3, Ordering::Relaxed);
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let sec = t0.elapsed().as_secs_f64().max(1e-6);
    let total_gb = (bytes as f64 * passes as f64) / 1_000_000_000.0;
    (total_gb / sec, sink.load(Ordering::Relaxed))
}

fn probe_drive_json(name: &str, path: &str, ioring: &Option<IoRingApi>, sustained_sec: u64) -> (String, f64) {
    eprintln!("[probe] Drive {name}: opening {path}");
    let (_, fsize) = match open_ro(path, FILE_FLAG_NO_BUFFERING) {
        Ok(v) => v,
        Err(e) => {
            return (
                format!("{{\"drive\":\"{}\",\"path\":\"{}\",\"error\":\"{}\"}}", name, escape_json(path), escape_json(&e)),
                0.0,
            )
        }
    };

    eprintln!("[probe] Drive {name}: sequential (buffered & unbuffered 4MB)...");
    let buf_seq = bench_seq(path, FILE_FLAG_SEQUENTIAL_SCAN, 4 * 1024 * 1024, 512 * 1024 * 1024);
    let nobuf_seq = bench_seq(path, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, 4 * 1024 * 1024, 512 * 1024 * 1024);

    eprintln!("[probe] Drive {name}: random expert blocks (256K/1M/4M/16M)...");
    let r256k = bench_rand_nobuf(path, 256 * 1024, 256);
    let r1m = bench_rand_nobuf(path, 1024 * 1024, 256);
    let r4m = bench_rand_nobuf(path, 4 * 1024 * 1024, 128);
    let r16m = bench_rand_nobuf(path, 16 * 1024 * 1024, 32);

    eprintln!("[probe] Drive {name}: async Overlapped (Q=4/8/16)...");
    let ov_q4 = bench_overlapped_async(path, 1024 * 1024, 4, 256, None);
    let ov_q8 = bench_overlapped_async(path, 1024 * 1024, 8, 256, None);
    let ov_q16 = bench_overlapped_async(path, 1024 * 1024, 16, 256, None);

    eprintln!("[probe] Drive {name}: Windows 11 IORING (Q=8/16)...");
    let (io_q8, io_q16) = match ioring {
        Some(api) => (
            bench_ioring(api, path, 1024 * 1024, 8, 256),
            bench_ioring(api, path, 1024 * 1024, 16, 256),
        ),
        None => (
            IoMetric::err("IORING unavailable".into()),
            IoMetric::err("IORING unavailable".into()),
        ),
    };

    eprintln!("[probe] Drive {name}: sustained {sustained_sec}s thermal sweep...");
    let sustained = if sustained_sec > 0 {
        bench_sustained(path, sustained_sec, 5)
    } else {
        vec![]
    };
    let sust_str = sustained
        .iter()
        .map(|v| format!("{v:.2}"))
        .collect::<Vec<_>>()
        .join(",");

    let json = format!(
        concat!(
            "{{",
            "\"drive\":\"{}\",",
            "\"file\":\"{}\",",
            "\"file_gb\":{:.2},",
            "\"buffered_seq_4mb\":{},",
            "\"nobuf_seq_4mb\":{},",
            "\"nobuf_rand_256kb\":{},",
            "\"nobuf_rand_1mb\":{},",
            "\"nobuf_rand_4mb\":{},",
            "\"nobuf_rand_16mb\":{},",
            "\"overlapped_1mb_q4\":{},",
            "\"overlapped_1mb_q8\":{},",
            "\"overlapped_1mb_q16\":{},",
            "\"ioring_1mb_q8\":{},",
            "\"ioring_1mb_q16\":{},",
            "\"sustained_5s_windows_mbs\":[{}]",
            "}}"
        ),
        name,
        escape_json(path),
        fsize as f64 / (1024.0 * 1024.0 * 1024.0),
        buf_seq.to_json(),
        nobuf_seq.to_json(),
        r256k.to_json(),
        r1m.to_json(),
        r4m.to_json(),
        r16m.to_json(),
        ov_q4.to_json(),
        ov_q8.to_json(),
        ov_q16.to_json(),
        io_q8.to_json(),
        io_q16.to_json(),
        sust_str,
    );
    (json, ov_q8.mb_s)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut file_d: Option<String> = None;
    let mut file_e: Option<String> = None;
    let mut sustained_sec: u64 = 30;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--file-d" if i + 1 < args.len() => {
                file_d = Some(args[i + 1].clone());
                i += 2;
            }
            "--file-e" if i + 1 < args.len() => {
                file_e = Some(args[i + 1].clone());
                i += 2;
            }
            "--sustained-sec" if i + 1 < args.len() => {
                sustained_sec = args[i + 1].parse().unwrap_or(30);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut mem = MEMORYSTATUSEX {
        dwLength: core::mem::size_of::<MEMORYSTATUSEX>() as DWORD,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    unsafe { GlobalMemoryStatusEx(&mut mem) };

    let (ram_1t_gbs, ck1) = bench_ram_bandwidth(256, 1, 6);
    let (ram_4t_gbs, ck4) = bench_ram_bandwidth(512, 4, 6);
    let (ram_8t_gbs, ck8) = bench_ram_bandwidth(512, 8, 6);

    let ioring = unsafe { load_ioring_api() };
    let ioring_caps_json = match &ioring {
        Some(a) => format!(
            "{{\"available\":true,\"max_version\":{},\"max_sq\":{},\"max_cq\":{},\"feature_flags\":{},\"um_emulation\":{}}}",
            a.caps.MaxVersion,
            a.caps.MaxSubmissionQueueSize,
            a.caps.MaxCompletionQueueSize,
            a.caps.FeatureFlags,
            (a.caps.FeatureFlags & 1) != 0
        ),
        None => "{\"available\":false}".to_string(),
    };

    let (d_json, d_solo_ov8) = match &file_d {
        Some(p) => probe_drive_json("D", p, &ioring, sustained_sec),
        None => ("null".to_string(), 0.0),
    };
    let (e_json, e_solo_ov8) = match &file_e {
        Some(p) => probe_drive_json("E", p, &ioring, sustained_sec.min(20)),
        None => ("null".to_string(), 0.0),
    };

    // Dual-drive simultaneous parallel test (D: + E: concurrently for 6s with Overlapped Q=8 1MB)
    let dual_json = if let (Some(pd), Some(pe)) = (&file_d, &file_e) {
        let pd_c = pd.clone();
        let pe_c = pe.clone();
        let dur = Duration::from_secs(6);
        let h_d = thread::spawn(move || bench_overlapped_async(&pd_c, 1024 * 1024, 8, 100_000, Some(dur)));
        let h_e = thread::spawn(move || bench_overlapped_async(&pe_c, 1024 * 1024, 8, 100_000, Some(dur)));
        let res_d = h_d.join().unwrap_or_else(|_| IoMetric::err("thread panic".into()));
        let res_e = h_e.join().unwrap_or_else(|_| IoMetric::err("thread panic".into()));
        let combined = res_d.mb_s + res_e.mb_s;
        let ideal = (d_solo_ov8 + e_solo_ov8).max(1.0);
        let scaling_pct = (combined / ideal) * 100.0;
        let gain_over_d_pct = if d_solo_ov8 > 0.0 {
            ((combined - d_solo_ov8) / d_solo_ov8) * 100.0
        } else {
            0.0
        };
        format!(
            "{{\"d_solo_ov8_mbs\":{:.2},\"e_solo_ov8_mbs\":{:.2},\"d_parallel_mbs\":{:.2},\"e_parallel_mbs\":{:.2},\"combined_mbs\":{:.2},\"scaling_efficiency_pct\":{:.1},\"gain_over_d_pct\":{:.1},\"d_p50_us\":{:.1},\"e_p50_us\":{:.1}}}",
            d_solo_ov8, e_solo_ov8, res_d.mb_s, res_e.mb_s, combined, scaling_pct, gain_over_d_pct, res_d.p50_us, res_e.p50_us
        )
    } else {
        "null".to_string()
    };

    println!(
        concat!(
            "{{",
            "\"ram\":{{",
            "\"total_gb\":{:.2},",
            "\"avail_gb\":{:.2},",
            "\"used_pct\":{},",
            "\"read_1t_gbs\":{:.2},",
            "\"read_4t_gbs\":{:.2},",
            "\"read_8t_gbs\":{:.2},",
            "\"checksum\":{}",
            "}},",
            "\"ioring_capabilities\":{},",
            "\"drive_d\":{},",
            "\"drive_e\":{},",
            "\"dual_drive_parallel\":{}",
            "}}"
        ),
        mem.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.ullAvailPhys as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.dwMemoryLoad,
        ram_1t_gbs,
        ram_4t_gbs,
        ram_8t_gbs,
        ck1 ^ ck4 ^ ck8,
        ioring_caps_json,
        d_json,
        e_json,
        dual_json,
    );
}

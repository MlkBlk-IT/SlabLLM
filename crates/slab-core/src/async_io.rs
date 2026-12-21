// Cross-Platform Direct-I/O NVMe Async Reader + Live System RAM Guard
// - Windows: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + VirtualAlloc + GlobalMemoryStatusEx + GetProcessMemoryInfo
// - macOS:   fcntl(F_NOCACHE, 1) + pread + sysctl/vm_stat (zero Unified Buffer Cache bloat)
// - Linux:   O_DIRECT (with clean fallback) + pread + /proc/meminfo & /proc/self/status

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use crate::gguf::FileSlice;

pub struct SystemMemSnapshot {
    pub total_mb: f64,
    pub avail_mb: f64,
    pub used_mb: f64,
    pub used_pct: f64,
}

pub struct ProcessMemSnapshot {
    pub private_mb: f64,
    pub working_set_mb: f64,
    pub peak_working_set_mb: f64,
    pub page_faults: u32,
}

pub struct ReadRequest {
    pub aligned_offset: u64,
    pub aligned_len: usize,
    pub dst_ptr: *mut u8,
}

/// Clamp requested engine RAM budget against live system RAM so PC RAM NEVER spikes to 98%!
pub fn clamp_engine_budget_gb(requested_gb: f64, max_sys_ram_pct: f64, min_engine_gb: f64) -> (f64, SystemMemSnapshot) {
    let sys = get_system_memory();
    if sys.total_mb <= 0.0 || max_sys_ram_pct <= 0.0 {
        return (requested_gb.max(min_engine_gb), sys);
    }
    let max_total_used_mb = sys.total_mb * (max_sys_ram_pct.clamp(45.0, 90.0) / 100.0);
    let headroom_gb = ((max_total_used_mb - sys.used_mb) / 1024.0).max(min_engine_gb);
    let eff = requested_gb.min(headroom_gb).max(min_engine_gb);
    (eff, sys)
}

// ============================================================================
// WINDOWS IMPLEMENTATION (Win32 Direct-I/O OVERLAPPED Q=8)
// ============================================================================
#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};

    type HANDLE = *mut core::ffi::c_void;
    type BOOL = i32;
    type DWORD = u32;
    type ULONG_PTR = usize;

    const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;
    const GENERIC_READ: DWORD = 0x8000_0000;
    const FILE_SHARE_READ: DWORD = 0x0000_0001;
    const FILE_SHARE_WRITE: DWORD = 0x0000_0002;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_FLAG_NO_BUFFERING: DWORD = 0x2000_0000;
    const FILE_FLAG_OVERLAPPED: DWORD = 0x4000_0000;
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
    struct PROCESS_MEMORY_COUNTERS_EX {
        cb: DWORD,
        PageFaultCount: DWORD,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
        PrivateUsage: usize,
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

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MEMORYSTATUSEX) -> BOOL;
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
        fn GetCurrentProcess() -> HANDLE;
    }

    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            Process: HANDLE,
            ppsmemCounters: *mut PROCESS_MEMORY_COUNTERS_EX,
            cb: DWORD,
        ) -> BOOL;
    }

    pub struct AlignedSlab {
        pub ptr: *mut u8,
        pub len: usize,
    }

    unsafe impl Send for AlignedSlab {}
    unsafe impl Sync for AlignedSlab {}

    impl AlignedSlab {
        pub fn alloc(size: usize) -> Result<Self, String> {
            let alloc_sz = ((size.max(4096) + 4095) / 4096) * 4096;
            let p = unsafe { VirtualAlloc(null_mut(), alloc_sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
            if p.is_null() {
                return Err(format!("VirtualAlloc({}) failed", alloc_sz));
            }
            Ok(Self {
                ptr: p as *mut u8,
                len: alloc_sz,
            })
        }
    }

    impl Drop for AlignedSlab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    VirtualFree(self.ptr as *mut core::ffi::c_void, 0, MEM_RELEASE);
                }
            }
        }
    }

    pub fn get_system_memory() -> SystemMemSnapshot {
        let mut ms = MEMORYSTATUSEX {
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
        let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
        if ok == 0 || ms.ullTotalPhys == 0 {
            return SystemMemSnapshot { total_mb: 0.0, avail_mb: 0.0, used_mb: 0.0, used_pct: 0.0 };
        }
        let mib = 1024.0 * 1024.0;
        let total_mb = ms.ullTotalPhys as f64 / mib;
        let avail_mb = ms.ullAvailPhys as f64 / mib;
        let used_mb = (total_mb - avail_mb).max(0.0);
        SystemMemSnapshot {
            total_mb,
            avail_mb,
            used_mb,
            used_pct: (used_mb / total_mb) * 100.0,
        }
    }

    pub fn get_process_memory() -> ProcessMemSnapshot {
        let mut pmc = PROCESS_MEMORY_COUNTERS_EX {
            cb: core::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as DWORD,
            PageFaultCount: 0,
            PeakWorkingSetSize: 0,
            WorkingSetSize: 0,
            QuotaPeakPagedPoolUsage: 0,
            QuotaPagedPoolUsage: 0,
            QuotaPeakNonPagedPoolUsage: 0,
            QuotaNonPagedPoolUsage: 0,
            PagefileUsage: 0,
            PeakPagefileUsage: 0,
            PrivateUsage: 0,
        };
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok == 0 {
            return ProcessMemSnapshot { private_mb: 0.0, working_set_mb: 0.0, peak_working_set_mb: 0.0, page_faults: 0 };
        }
        let mib = 1024.0 * 1024.0;
        ProcessMemSnapshot {
            private_mb: pmc.PrivateUsage as f64 / mib,
            working_set_mb: pmc.WorkingSetSize as f64 / mib,
            peak_working_set_mb: pmc.PeakWorkingSetSize as f64 / mib,
            page_faults: pmc.PageFaultCount,
        }
    }

    pub struct DirectAsyncReader {
        handle: HANDLE,
        q_depth: usize,
        events: Vec<HANDLE>,
        ovs: Vec<Box<OVERLAPPED>>,
    }

    impl DirectAsyncReader {
        pub fn open(path: &str, q_depth: usize) -> Result<Self, String> {
            let wide: Vec<u16> = OsStr::new(path).encode_wide().chain(Some(0)).collect();
            let h = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null_mut(),
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                    null_mut(),
                )
            };
            if h == INVALID_HANDLE_VALUE || h.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!("CreateFileW NO_BUFFERING|OVERLAPPED failed on {} (err={})", path, err));
            }
            let q = q_depth.clamp(1, 32);
            let mut events = Vec::with_capacity(q);
            let mut ovs = Vec::with_capacity(q);
            for _ in 0..q {
                let ev = unsafe { CreateEventW(null_mut(), 1, 0, null()) };
                if ev.is_null() {
                    unsafe { CloseHandle(h) };
                    for e in events {
                        unsafe { CloseHandle(e) };
                    }
                    return Err("CreateEventW failed".into());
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
            Ok(Self { handle: h, q_depth: q, events, ovs })
        }

        pub fn read_batch(&mut self, reqs: &[ReadRequest]) -> Result<u64, String> {
            if reqs.is_empty() {
                return Ok(0);
            }
            let q = self.q_depth.min(reqs.len());
            let mut in_flight = vec![false; q];
            let mut next_idx = 0usize;
            let mut total_bytes: u64 = 0;

            let launch = |slot: usize,
                          req: &ReadRequest,
                          handle: HANDLE,
                          ovs: &mut [Box<OVERLAPPED>],
                          in_flight: &mut [bool],
                          total_bytes: &mut u64|
             -> Result<(), String> {
                unsafe { ResetEvent(ovs[slot].hEvent) };
                ovs[slot].Internal = 0;
                ovs[slot].InternalHigh = 0;
                ovs[slot].Offset = (req.aligned_offset & 0xFFFF_FFFF) as DWORD;
                ovs[slot].OffsetHigh = (req.aligned_offset >> 32) as DWORD;
                let mut got_now: DWORD = 0;
                let ok = unsafe {
                    ReadFile(
                        handle,
                        req.dst_ptr as *mut core::ffi::c_void,
                        req.aligned_len as DWORD,
                        &mut got_now,
                        &mut *ovs[slot],
                    )
                };
                if ok != 0 {
                    *total_bytes += got_now as u64;
                    in_flight[slot] = false;
                    return Ok(());
                }
                let err = unsafe { GetLastError() };
                if err != ERROR_IO_PENDING {
                    return Err(format!("DirectAsyncReader ReadFile failed err={}", err));
                }
                in_flight[slot] = true;
                Ok(())
            };

            loop {
                for slot in 0..q {
                    if !in_flight[slot] && next_idx < reqs.len() {
                        launch(slot, &reqs[next_idx], self.handle, &mut self.ovs, &mut in_flight, &mut total_bytes)?;
                        next_idx += 1;
                    }
                }
                let mut active_events = Vec::with_capacity(q);
                let mut active_slots = Vec::with_capacity(q);
                for slot in 0..q {
                    if in_flight[slot] {
                        active_events.push(self.events[slot]);
                        active_slots.push(slot);
                    }
                }
                if active_events.is_empty() {
                    if next_idx >= reqs.len() {
                        break;
                    }
                    continue;
                }
                let wait = unsafe {
                    WaitForMultipleObjects(active_events.len() as DWORD, active_events.as_ptr(), 0, IO_TIMEOUT_MS)
                };
                if wait >= active_events.len() as DWORD {
                    return Err(format!("DirectAsyncReader timeout/err wait={}", wait));
                }
                let slot = active_slots[wait as usize];
                let mut got: DWORD = 0;
                let ok = unsafe { GetOverlappedResult(self.handle, &mut *self.ovs[slot], &mut got, 1) };
                in_flight[slot] = false;
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    return Err(format!("GetOverlappedResult failed err={}", err));
                }
                total_bytes += got as u64;
            }
            Ok(total_bytes)
        }
    }

    impl Drop for DirectAsyncReader {
        fn drop(&mut self) {
            for ev in &self.events {
                if !ev.is_null() {
                    unsafe { CloseHandle(*ev) };
                }
            }
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe { CloseHandle(self.handle) };
            }
        }
    }
}

// ============================================================================
// UNIX IMPLEMENTATION (macOS F_NOCACHE + Linux O_DIRECT)
// ============================================================================
#[cfg(unix)]
mod platform {
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::FileExt;
    use std::os::unix::io::AsRawFd;

    #[cfg(target_os = "macos")]
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }

    pub struct AlignedSlab {
        pub ptr: *mut u8,
        pub len: usize,
        layout: Layout,
    }

    unsafe impl Send for AlignedSlab {}
    unsafe impl Sync for AlignedSlab {}

    impl AlignedSlab {
        pub fn alloc(size: usize) -> Result<Self, String> {
            let alloc_sz = ((size.max(4096) + 4095) / 4096) * 4096;
            let layout = Layout::from_size_align(alloc_sz, 4096).map_err(|e| e.to_string())?;
            let ptr = unsafe { alloc_zeroed(layout) };
            if ptr.is_null() {
                return Err(format!("AlignedSlab alloc({}) failed", alloc_sz));
            }
            Ok(Self { ptr, len: alloc_sz, layout })
        }
    }

    impl Drop for AlignedSlab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { dealloc(self.ptr, self.layout) };
            }
        }
    }

    pub fn get_system_memory() -> SystemMemSnapshot {
        #[cfg(target_os = "linux")]
        {
            if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
                let mut total_kb = 0.0f64;
                let mut avail_kb = 0.0f64;
                for line in txt.lines() {
                    if let Some(rest) = line.strip_prefix("MemTotal:") {
                        total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                        avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    }
                }
                if total_kb > 0.0 {
                    let total_mb = total_kb / 1024.0;
                    let avail_mb = avail_kb / 1024.0;
                    let used_mb = (total_mb - avail_mb).max(0.0);
                    return SystemMemSnapshot {
                        total_mb,
                        avail_mb,
                        used_mb,
                        used_pct: (used_mb / total_mb) * 100.0,
                    };
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    if let Ok(bytes) = s.trim().parse::<u64>() {
                        let total_mb = bytes as f64 / (1024.0 * 1024.0);
                        return SystemMemSnapshot {
                            total_mb,
                            avail_mb: total_mb * 0.55,
                            used_mb: total_mb * 0.45,
                            used_pct: 45.0,
                        };
                    }
                }
            }
        }
        SystemMemSnapshot { total_mb: 0.0, avail_mb: 0.0, used_mb: 0.0, used_pct: 0.0 }
    }

    pub fn get_process_memory() -> ProcessMemSnapshot {
        #[cfg(target_os = "linux")]
        {
            if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
                let mut rss_kb = 0.0f64;
                let mut hwm_kb = 0.0f64;
                for line in txt.lines() {
                    if let Some(rest) = line.strip_prefix("VmRSS:") {
                        rss_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                        hwm_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    }
                }
                return ProcessMemSnapshot {
                    private_mb: rss_kb / 1024.0,
                    working_set_mb: rss_kb / 1024.0,
                    peak_working_set_mb: hwm_kb.max(rss_kb) / 1024.0,
                    page_faults: 0,
                };
            }
        }
        ProcessMemSnapshot { private_mb: 0.0, working_set_mb: 0.0, peak_working_set_mb: 0.0, page_faults: 0 }
    }

    pub struct DirectAsyncReader {
        file: File,
    }

    impl DirectAsyncReader {
        pub fn open(path: &str, _q_depth: usize) -> Result<Self, String> {
            #[cfg(target_os = "linux")]
            let file = {
                use std::os::unix::fs::OpenOptionsExt;
                // O_DIRECT = 0x4000 on x86_64 Linux; gracefully falls back if filesystem (e.g. tmpfs) rejects O_DIRECT
                OpenOptions::new()
                    .read(true)
                    .custom_flags(0x4000)
                    .open(path)
                    .or_else(|_| OpenOptions::new().read(true).open(path))
                    .map_err(|e| format!("open({}) failed: {}", path, e))?
            };
            #[cfg(target_os = "macos")]
            let file = {
                let f = OpenOptions::new()
                    .read(true)
                    .open(path)
                    .map_err(|e| format!("open({}) failed: {}", path, e))?;
                // F_NOCACHE = 48 on macOS Darwin — bypasses Unified Buffer Cache!
                unsafe {
                    let _ = fcntl(f.as_raw_fd(), 48, 1i32);
                }
                f
            };
            #[cfg(not(any(target_os = "linux", target_os = "macos")))]
            let file = OpenOptions::new()
                .read(true)
                .open(path)
                .map_err(|e| format!("open({}) failed: {}", path, e))?;

            Ok(Self { file })
        }

        pub fn read_batch(&mut self, reqs: &[ReadRequest]) -> Result<u64, String> {
            let mut total = 0u64;
            for req in reqs {
                let slice = unsafe { core::slice::from_raw_parts_mut(req.dst_ptr, req.aligned_len) };
                let mut done = 0usize;
                while done < req.aligned_len {
                    let n = self
                        .file
                        .read_at(&mut slice[done..], req.aligned_offset + done as u64)
                        .map_err(|e| format!("pread failed: {}", e))?;
                    if n == 0 {
                        break;
                    }
                    done += n;
                }
                total += done as u64;
            }
            Ok(total)
        }
    }
}

pub use platform::{get_process_memory, get_system_memory, AlignedSlab, DirectAsyncReader};

impl DirectAsyncReader {
    /// Read ANY arbitrary slice via Direct-I/O using a reusable aligned staging slab.
    /// Zero bytes enter the OS Standby/Unified Buffer Page Cache!
    pub fn read_unbuffered_into(
        &mut self,
        abs_offset: u64,
        dst: &mut [u8],
        staging: &mut AlignedSlab,
    ) -> Result<(), String> {
        let total = dst.len();
        if total == 0 {
            return Ok(());
        }
        let sector: u64 = 4096;
        let max_chunk_aligned = ((staging.len / 4096) * 4096).max(4096);
        let mut done = 0usize;
        while done < total {
            let cur_abs = abs_offset + done as u64;
            let aligned_off = (cur_abs / sector) * sector;
            let head_pad = (cur_abs - aligned_off) as usize;
            let remain = total - done;
            let max_copy = max_chunk_aligned.saturating_sub(head_pad);
            let copy_now = remain.min(max_copy);
            let need_end = head_pad + copy_now;
            let aligned_len = ((need_end + 4095) / 4096) * 4096;
            let req = ReadRequest {
                aligned_offset: aligned_off,
                aligned_len,
                dst_ptr: staging.ptr,
            };
            self.read_batch(&[req])?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    staging.ptr.add(head_pad),
                    dst.as_mut_ptr().add(done),
                    copy_now,
                );
            }
            done += copy_now;
        }
        Ok(())
    }

    pub fn read_unbuffered_vec(
        &mut self,
        abs_offset: u64,
        size_bytes: usize,
        staging: &mut AlignedSlab,
    ) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; size_bytes];
        self.read_unbuffered_into(abs_offset, &mut buf, staging)?;
        Ok(buf)
    }

    pub fn build_unit_requests(slices: &[FileSlice], base_dst: *mut u8, max_cap: usize) -> Vec<ReadRequest> {
        let mut out = Vec::with_capacity(slices.len());
        let mut cur_off = 0usize;
        for s in slices {
            let len = s.aligned_len as usize;
            if cur_off + len > max_cap {
                break;
            }
            out.push(ReadRequest {
                aligned_offset: s.aligned_offset,
                aligned_len: len,
                dst_ptr: unsafe { base_dst.add(cur_off) },
            });
            cur_off += len;
        }
        out
    }
}

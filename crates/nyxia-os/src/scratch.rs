//! Scratch files: disk space a process uses in place of memory. A scratch file is gone once it is
//! closed, or once its process ends however it ends, so nothing is left to clean up.

use std::fmt::Debug;
use std::io;
use std::path::Path;

/// One open scratch file.
pub trait ScratchFile: Send + Sync + Debug {
    /// Write all of `bytes` at `offset`.
    ///
    /// # Errors
    /// When the file takes less than all of them, as on a full disk.
    fn write_at(&self, offset: u64, bytes: &[u8]) -> io::Result<()>;

    /// Fill `bytes` from `offset`.
    ///
    /// # Errors
    /// When the file holds less than that there.
    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()>;
}

/// Where scratch files come from.
pub trait HostScratch: Send + Sync + Debug {
    /// A new, empty file in `directory`, for this process alone.
    ///
    /// # Errors
    /// When none can be made. [`io::ErrorKind::Unsupported`] on a system that has none, where a
    /// caller keeps everything in memory.
    fn create(&self, directory: &Path) -> io::Result<Box<dyn ScratchFile>>;

    /// Bytes this process may still write to the volume holding `directory`, or `None` where the
    /// system gives no answer.
    fn available_space(&self, directory: &Path) -> Option<u64>;
}

/// The scratch files of the system this runs on.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeScratch;

impl HostScratch for NativeScratch {
    fn create(&self, directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        imp::create(directory)
    }

    fn available_space(&self, directory: &Path) -> Option<u64> {
        imp::available_space(directory)
    }
}

#[cfg(any(windows, unix))]
mod native {
    use std::fs::{File, OpenOptions};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A name no other scratch file of this process has.
    pub(super) fn new_path(directory: &Path) -> PathBuf {
        static MADE: AtomicU64 = AtomicU64::new(0);
        directory.join(format!(
            "nyxia-scratch-{}-{}",
            std::process::id(),
            MADE.fetch_add(1, Ordering::Relaxed)
        ))
    }

    pub(super) fn options() -> OpenOptions {
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        options
    }

    #[derive(Debug)]
    pub(super) struct Native(pub(super) File);
}

#[cfg(windows)]
mod imp {
    use super::native::{Native, new_path, options};
    use super::{Path, ScratchFile, io};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_DELETE_ON_CLOSE, GetDiskFreeSpaceExW};

    pub(super) fn create(directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        let file = options()
            .share_mode(0)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
            .open(new_path(directory))?;
        Ok(Box::new(Native(file)))
    }

    impl ScratchFile for Native {
        fn write_at(&self, mut offset: u64, mut bytes: &[u8]) -> io::Result<()> {
            while !bytes.is_empty() {
                let written = self.0.seek_write(bytes, offset)?;
                if written == 0 {
                    return Err(io::ErrorKind::WriteZero.into());
                }
                offset += written as u64;
                bytes = &bytes[written..];
            }
            Ok(())
        }

        fn read_at(&self, mut offset: u64, mut bytes: &mut [u8]) -> io::Result<()> {
            while !bytes.is_empty() {
                let read = self.0.seek_read(bytes, offset)?;
                if read == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                offset += read as u64;
                bytes = &mut bytes[read..];
            }
            Ok(())
        }
    }

    pub(super) fn available_space(path: &Path) -> Option<u64> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut available = 0;
        // SAFETY: a NUL-terminated path and one live output; the others may be null.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut available,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(available)
    }
}

#[cfg(unix)]
mod imp {
    use super::native::{Native, new_path, options};
    use super::{Path, ScratchFile, io};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};

    pub(super) fn create(directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        let path = new_path(directory);
        let file = options().mode(0o600).open(&path)?;
        // The open descriptor keeps the file; no name is left to clean up.
        std::fs::remove_file(&path)?;
        Ok(Box::new(Native(file)))
    }

    impl ScratchFile for Native {
        fn write_at(&self, offset: u64, bytes: &[u8]) -> io::Result<()> {
            self.0.write_all_at(bytes, offset)
        }

        fn read_at(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
            self.0.read_exact_at(bytes, offset)
        }
    }

    pub(super) fn available_space(path: &Path) -> Option<u64> {
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: a zeroed statvfs is a valid output for the call.
        let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: a NUL-terminated path and a live output.
        if unsafe { libc::statvfs(path.as_ptr(), &mut stats) } != 0 {
            return None;
        }
        // The field widths differ between platforms.
        #[allow(clippy::unnecessary_cast)]
        Some((stats.f_bavail as u64).saturating_mul(stats.f_frsize as u64))
    }
}

#[cfg(not(any(windows, unix)))]
mod imp {
    use super::{Path, ScratchFile, io};

    pub(super) fn create(_directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub(super) fn available_space(_directory: &Path) -> Option<u64> {
        None
    }
}

#[cfg(all(test, any(windows, unix)))]
mod tests {
    use super::*;

    #[test]
    fn a_scratch_file_gives_back_what_it_took_and_leaves_nothing() {
        let dir = std::env::temp_dir().join(format!("nyxia-os-scratch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a directory");
        let file = NativeScratch.create(&dir).expect("a scratch file");
        file.write_at(0, b"first").expect("written");
        file.write_at(5, b"second").expect("appended");
        let mut read = [0; 6];
        file.read_at(5, &mut read).expect("read");
        assert_eq!(&read, b"second");
        assert!(file.read_at(8, &mut read).is_err(), "past the end");
        assert!(NativeScratch.available_space(&dir).expect("an answer") > 0);
        drop(file);
        assert_eq!(std::fs::read_dir(&dir).expect("the directory").count(), 0);
        std::fs::remove_dir(&dir).expect("removed");
    }
}

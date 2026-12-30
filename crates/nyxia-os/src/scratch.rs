//! Scratch files: disk space a process uses in place of memory. The system removes a scratch file
//! when it is closed or its process ends. A name can still be left: after a loss of power on
//! Windows, or when a Unix process is ended between making its file and unlinking it.
//! [`HostScratch::remove_leftovers`] clears those.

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

    /// Remove the scratch files that earlier processes left in `directory`. One that a running
    /// process still uses is not harmed.
    fn remove_leftovers(&self, directory: &Path) {
        let _ = directory;
    }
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

    #[cfg(any(windows, unix))]
    fn remove_leftovers(&self, directory: &Path) {
        native::remove_leftovers(directory);
    }
}

#[cfg(any(windows, unix))]
mod native {
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const PREFIX: &str = "nyxia-scratch-";
    /// Names tried before giving up, should left files hold the first ones.
    const NAMES_TRIED: usize = 1024;

    /// Make a file under a name nothing else holds. A process id is used again in time, so a
    /// name that exists, left by an earlier process, is passed over.
    pub(super) fn open_new(directory: &Path, options: &OpenOptions) -> io::Result<(PathBuf, File)> {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let mut last = None;
        for _ in 0..NAMES_TRIED {
            let number = MADE.fetch_add(1, Ordering::Relaxed);
            let path = directory.join(format!("{PREFIX}{}-{number}", std::process::id()));
            match options.open(&path) {
                Ok(file) => return Ok((path, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => last = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last.unwrap_or_else(|| io::ErrorKind::AlreadyExists.into()))
    }

    /// Whether `name` is one that [`open_new`] gives.
    fn is_ours(name: &str) -> bool {
        let number = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
        name.strip_prefix(PREFIX)
            .and_then(|rest| rest.split_once('-'))
            .is_some_and(|(process, made)| number(process) && number(made))
    }

    pub(super) fn remove_leftovers(directory: &Path) {
        let Ok(entries) = std::fs::read_dir(directory) else {
            return;
        };
        for entry in entries.flatten() {
            if entry.file_name().to_str().is_some_and(is_ours) {
                // Windows refuses to remove a file that a process holds open unshared, and on
                // Unix a held file needs no name.
                let _ = std::fs::remove_file(entry.path());
            }
        }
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
    use super::native::{Native, open_new, options};
    use super::{Path, ScratchFile, io};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_DELETE_ON_CLOSE, GetDiskFreeSpaceExW};

    pub(super) fn create(directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        let mut options = options();
        options
            .share_mode(0)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE);
        let (_, file) = open_new(directory, &options)?;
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
    use super::native::{Native, open_new, options};
    use super::{Path, ScratchFile, io};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};

    pub(super) fn create(directory: &Path) -> io::Result<Box<dyn ScratchFile>> {
        let mut options = options();
        options.mode(0o600);
        let (path, file) = open_new(directory, &options)?;
        // The open descriptor keeps the file; the name goes at once.
        match std::fs::remove_file(&path) {
            // Another process's sweep was quicker.
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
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

    #[test]
    fn left_names_are_passed_over_and_then_removed_and_nothing_else_is() {
        let dir = std::env::temp_dir().join(format!("nyxia-os-leftovers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a directory");
        // What an earlier process with this process id could have left.
        for number in 0..8 {
            let name = format!("nyxia-scratch-{}-{number}", std::process::id());
            std::fs::write(dir.join(name), b"left").expect("written");
        }
        let kept = [
            "nyxia-scratch-notes",
            "nyxia-scratch-1-2.txt",
            "shaders.spvcache",
        ];
        for name in kept {
            std::fs::write(dir.join(name), b"kept").expect("written");
        }

        let file = NativeScratch.create(&dir).expect("a free name");
        file.write_at(0, b"live").expect("written");
        NativeScratch.remove_leftovers(&dir);

        let mut read = [0; 4];
        file.read_at(0, &mut read)
            .expect("the live file is unharmed");
        assert_eq!(&read, b"live");
        drop(file);
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .expect("the directory")
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        let mut expected = kept.map(String::from);
        expected.sort();
        assert_eq!(names, expected);
        std::fs::remove_dir_all(&dir).expect("removed");
    }
}

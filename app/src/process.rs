use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, Write},
    os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::CommandExt,
    },
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
};
use windows_sys::Win32::System::{JobObjects::*, Threading::CREATE_NO_WINDOW};

pub struct Engine {
    job: OwnedHandle,
    stop: AtomicBool,
    active: std::sync::RwLock<()>,
    work: std::path::PathBuf,
}

impl Engine {
    pub fn new(work: std::path::PathBuf) -> io::Result<Self> {
        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let job = OwnedHandle::from_raw_handle(handle);
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of_val(&limits) as u32,
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                job,
                work,
                active: Default::default(),
                stop: AtomicBool::new(false),
            })
        }
    }
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
    pub fn cancel(&self) {
        self.stop.store(true, Ordering::SeqCst);
        unsafe {
            TerminateJobObject(self.job.as_raw_handle(), 1);
        }
        drop(self.active.write());
    }
    pub fn run(
        &self,
        request: Value,
        mut progress: impl FnMut(&str, f64, u64),
    ) -> io::Result<Value> {
        let _running = self.active.read().map_err(|_| io::ErrorKind::Interrupted)?;
        if self.stopped() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        // Parent owns disposable files even when the child is killed during ZIP extraction or encoding.
        let temp = tempfile::tempdir_in(&self.work)?;
        let mut child = Command::new(std::env::current_exe()?)
            .arg("serve")
            .env("TEMP", temp.path())
            .env("TMP", temp.path())
            .env("WT2DCS_STAGE", temp.path())
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let result = (|| {
            // No input until all descendants can be stopped together.
            if unsafe { AssignProcessToJobObject(self.job.as_raw_handle(), child.as_raw_handle()) }
                == 0
            {
                return Err(io::Error::last_os_error());
            }
            if self.stopped() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            writeln!(child.stdin.take().unwrap(), "{request}")?;
            let mut answer = None;
            for line in BufReader::new(child.stdout.take().unwrap()).lines() {
                let msg: Value = serde_json::from_str(&line?)?;
                if let Some(step) = msg["step"].as_str() {
                    progress(
                        step,
                        msg["done"].as_f64().unwrap_or(0.).clamp(0., 1.),
                        msg["seconds"].as_u64().unwrap_or_default(),
                    );
                } else if msg.get("error").is_some() || msg.get("result").is_some() {
                    answer = Some(msg);
                }
            }
            Ok(answer.unwrap_or_else(
                || json!({"error":"conversion","details":"No result from converter"}),
            ))
        })();
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait()?;
        if !status.success() && result.as_ref().is_ok_and(|v| v.get("error").is_none()) {
            return Err(io::Error::other(status.to_string()));
        }
        result
    }
}

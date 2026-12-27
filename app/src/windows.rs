use std::{
    env,
    ffi::OsString,
    fs, io, mem,
    os::windows::ffi::OsStringExt,
    path::{Path, PathBuf},
    ptr,
};
use windows_sys::Win32::{
    Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
    Globalization::GetUserDefaultUILanguage,
    Storage::FileSystem::{GetDiskFreeSpaceExW, GetDriveTypeW, GetLogicalDrives},
    System::{Com::CoTaskMemFree, Diagnostics::ToolHelp::*},
    UI::Shell::{FOLDERID_SavedGames, SHGetKnownFolderPath},
};
use winreg::{RegKey, enums::*};

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

pub fn saved_games() -> io::Result<PathBuf> {
    unsafe {
        let mut raw = ptr::null_mut();
        let hr = SHGetKnownFolderPath(&FOLDERID_SavedGames, 0, ptr::null_mut(), &mut raw);
        if hr < 0 {
            return Err(io::Error::from_raw_os_error(hr));
        }
        let mut n = 0;
        while *raw.add(n) != 0 {
            n += 1;
        }
        let path = OsString::from_wide(std::slice::from_raw_parts(raw, n));
        CoTaskMemFree(raw.cast());
        Ok(path.into())
    }
}

pub fn language() -> &'static str {
    if unsafe { GetUserDefaultUILanguage() } & 1023 == 4 {
        "zh"
    } else {
        "en"
    }
}

pub fn disk_ok(path: &Path) -> bool {
    // An isolated Saved Games destination need not exist until the first install.
    let Some(path) = path.ancestors().find(|p| p.is_dir()) else {
        return false;
    };
    let mut free = 0;
    unsafe {
        GetDiskFreeSpaceExW(
            wide(path).as_ptr(),
            &mut free,
            ptr::null_mut(),
            ptr::null_mut(),
        ) != 0
            && free >= 5 * 1024 * 1024 * 1024
    }
}

pub fn running() -> bool {
    unsafe {
        let handle = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if handle == INVALID_HANDLE_VALUE {
            return true;
        }
        let mut entry: PROCESSENTRY32W = mem::zeroed();
        entry.dwSize = mem::size_of_val(&entry) as u32;
        let mut more = Process32FirstW(handle, &mut entry);
        let mut found = more == 0;
        while more != 0 {
            let n = entry
                .szExeFile
                .iter()
                .position(|c| *c == 0)
                .unwrap_or(entry.szExeFile.len());
            if String::from_utf16_lossy(&entry.szExeFile[..n]).eq_ignore_ascii_case("DCS.exe") {
                found = true;
                break;
            }
            more = Process32NextW(handle, &mut entry);
        }
        CloseHandle(handle);
        found
    }
}

pub fn valid(kind: &str, path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    if kind == "game" {
        let res = path.join("content/base/res");
        res.join("dynModelDesc.bin").is_file()
            && res
                .join("aircrafts")
                .read_dir()
                .into_iter()
                .flatten()
                .flatten()
                .any(|f| {
                    f.path()
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("grp"))
                })
    } else {
        path.join("CoreMods").is_dir() && path.join("Bazar").is_dir()
    }
}

fn registry(key: &str, name: &str) -> Vec<PathBuf> {
    let mut paths = vec![];
    for hive in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        for view in [KEY_WOW64_64KEY, KEY_WOW64_32KEY] {
            if let Ok(value) = RegKey::predef(hive)
                .open_subkey_with_flags(format!("Software\\{key}"), KEY_READ | view)
                .and_then(|key| key.get_value::<OsString, _>(name))
                && !value.is_empty()
            {
                paths.push(value.into());
            }
        }
    }
    paths
}

pub fn search(kind: &str, roots: &[PathBuf], read: impl Fn(&str, &str) -> Vec<PathBuf>) -> PathBuf {
    let mut paths = vec![];
    if kind == "game" {
        for key in [
            r"Gaijin\WarThunder",
            r"Gaijin\War Thunder",
            r"Microsoft\Windows\CurrentVersion\Uninstall\WarThunder_is1",
        ] {
            for value in ["InstallLocation", "InstallPath", "Path"] {
                paths.extend(read(key, value));
            }
        }
        for root in roots {
            for name in ["War Thunder", "WarThunder", "Gaijin/War Thunder"] {
                paths.push(root.join(name));
            }
        }
    } else {
        for name in ["DCS World", "DCS World OpenBeta", "DCS World OpenBeta 2"] {
            paths.extend(read(&format!("Eagle Dynamics\\{name}"), "Path"));
            for root in roots {
                paths.push(root.join(name));
                paths.push(root.join("Eagle Dynamics").join(name));
            }
        }
    }
    if let Some(found) = paths.into_iter().find(|p| valid(kind, p)) {
        return found;
    }
    let mut steam = read(r"Valve\Steam", "SteamPath");
    steam.extend(read(r"Valve\Steam", "InstallPath"));
    for root in roots {
        steam.extend([root.join("Steam"), root.join("SteamLibrary")]);
    }
    for folder in steam {
        let vdf =
            fs::read_to_string(folder.join("steamapps/libraryfolders.vdf")).unwrap_or_default();
        let dirs = vdf.lines().filter_map(|line| {
            let mut parts = line.split('"');
            let key = parts.nth(1)?;
            if key != "path" && key.parse::<u32>().is_err() {
                return None;
            }
            Some(PathBuf::from(parts.nth(1)?.replace("\\\\", "\\")))
        });
        for library in std::iter::once(folder).chain(dirs) {
            for name in ["War Thunder", "DCSWorld", "DCS World"] {
                let path = library.join("steamapps/common").join(name);
                if valid(kind, &path) {
                    return path;
                }
            }
        }
    }
    PathBuf::new()
}

pub fn find(kind: &str) -> PathBuf {
    let mut roots: Vec<_> = ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"]
        .iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .collect();
    let drives = unsafe { GetLogicalDrives() };
    for i in 0..26 {
        if drives & (1 << i) == 0 {
            continue;
        }
        let path = PathBuf::from(format!("{}:\\", (b'A' + i) as char));
        if unsafe { GetDriveTypeW(wide(&path).as_ptr()) } == 3 {
            roots.push(path.join("Games"));
            roots.push(path);
        }
    }
    search(kind, &roots, registry)
}

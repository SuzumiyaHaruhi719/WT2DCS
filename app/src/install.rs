use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    os::windows::fs::MetadataExt,
    path::{Path, PathBuf},
    time::Duration,
};
use tempfile::{NamedTempFile, tempdir_in};

const MARK: &str = ".wt2dcs";
const EDITIONS: [&str; 2] = ["DCS", "DCS.openbeta"];
type Files = BTreeMap<String, (u64, u64)>;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Receipt {
    pub name: String,
    pub plane: String,
    pub image: String,
    copies: Vec<(String, String, String, Files)>,
}

pub fn store(path: &Path, value: &impl Serialize) -> io::Result<()> {
    let mut file = NamedTempFile::new_in(path.parent().unwrap())?;
    serde_json::to_writer(&mut file, value)?;
    file.persist(path)?;
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::other("Livery folder changed")
}

fn part(name: &str) -> io::Result<&str> {
    if name.ends_with([' ', '.'])
        || name.contains([':', '/', '\\'])
        || Path::new(name).file_name() != Some(name.as_ref())
    {
        return Err(invalid());
    }
    Ok(name)
}

fn checked(path: PathBuf) -> io::Result<PathBuf> {
    match path.symlink_metadata() {
        Ok(meta) if meta.file_attributes() & 0x400 != 0 || !meta.is_dir() => Err(invalid()),
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(path),
    }
}

fn parent(root: &Path, edition: &str, unit: &str) -> io::Result<PathBuf> {
    if !EDITIONS.contains(&edition) {
        return Err(invalid());
    }
    let base = checked(root.join(edition))?;
    let liveries = checked(base.join("Liveries"))?;
    checked(liveries.join(part(unit)?))
}

fn files(path: &Path) -> io::Result<Files> {
    let mut files = Files::new();
    for entry in path.read_dir()? {
        let entry = entry?;
        let meta = entry.path().symlink_metadata()?;
        if !meta.is_file() || meta.file_attributes() & 0x400 != 0 {
            return Err(invalid());
        }
        let name = entry.file_name().into_string().map_err(|_| invalid())?;
        if name != MARK {
            files.insert(name, (meta.len(), meta.last_write_time()));
        }
    }
    Ok(files)
}

impl Receipt {
    pub fn new(name: String, plane: String, image: String) -> Self {
        Self {
            name,
            plane,
            image,
            copies: vec![],
        }
    }

    pub fn install(
        &mut self,
        root: &Path,
        record: &Path,
        source: &Path,
        mut ready: impl FnMut() -> io::Result<()>,
    ) -> io::Result<PathBuf> {
        let unit = source
            .parent()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            .ok_or_else(invalid)?;
        let name = part(&self.name)?;
        let mut editions: Vec<_> = EDITIONS
            .into_iter()
            .filter(|e| root.join(e).is_dir())
            .collect();
        if editions.is_empty() {
            editions.push(EDITIONS[0])
        }
        let mut first = None;
        let list = files(source)?;
        if !list.contains_key("description.lua") {
            return Err(invalid());
        }
        for edition in editions {
            ready()?;
            let dir = parent(root, edition, unit)?;
            fs::create_dir_all(&dir)?;
            let temp = tempdir_in(&dir)?;
            let stage = temp.path().join("livery");
            fs::create_dir(&stage)?;
            for file in list.keys() {
                fs::copy(source.join(file), stage.join(file))?;
            }
            let id = record.file_stem().unwrap().to_string_lossy();
            fs::write(stage.join(MARK), id.as_bytes())?;
            let copied = files(&stage)?;
            ready()?;
            let mut dest = name.to_owned();
            let mut index = 1;
            while dir.join(&dest).try_exists()? {
                index += 1;
                dest = format!("{name} ({index})");
            }
            let folder = dir.join(&dest);
            // On Windows a directory rename fails if anyone created the destination meanwhile.
            fs::rename(&stage, &folder)?;
            self.copies
                .push((edition.into(), unit.into(), dest, copied));
            store(record, self)?;
            first.get_or_insert(folder);
        }
        first.ok_or_else(invalid)
    }

    pub fn installed(&self, root: &Path, record: &Path) -> io::Result<Vec<PathBuf>> {
        let mut result = vec![];
        for (edition, unit, name, list) in &self.copies {
            let path = checked(parent(root, edition, unit)?.join(part(name)?))?;
            if !path.try_exists()? {
                continue;
            }
            if files(&path)? != *list
                || fs::read_to_string(path.join(MARK))?
                    != record.file_stem().unwrap().to_string_lossy()
            {
                return Err(invalid());
            }
            result.push(path);
        }
        Ok(result)
    }

    pub fn remove(root: &Path, record: &Path) -> io::Result<()> {
        let info: Self = serde_json::from_reader(fs::File::open(record)?)?;
        let mut paths = info.installed(root, record)?.into_iter();
        for (edition, unit, name, list) in &info.copies {
            let path = parent(root, edition, unit)?.join(part(name)?);
            if !path.exists() {
                continue;
            }
            if paths.next().as_ref() != Some(&path) {
                return Err(invalid());
            }
            for file in list.keys() {
                fs::remove_file(path.join(part(file)?))?;
            }
            fs::remove_file(path.join(MARK))?;
            fs::remove_dir(path)?;
        }
        fs::remove_file(record)
    }
}

pub fn wait(
    mut running: impl FnMut() -> bool,
    mut waiting: impl FnMut(),
    stop: impl Fn() -> bool,
) -> io::Result<()> {
    while running() {
        waiting();
        for _ in 0..10 {
            if stop() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    if stop() {
        return Err(io::ErrorKind::Interrupted.into());
    }
    Ok(())
}

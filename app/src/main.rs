#![windows_subsystem = "windows"]

mod install;
mod process;
mod queue;
mod settings;
mod windows;

use queue::{App, Shared};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf, process::Command, sync::Arc};
use tauri::{Manager, State, WindowEvent};

#[tauri::command]
fn snapshot(app: State<Shared>) -> Value {
    app.lock().unwrap().state()
}

#[tauri::command]
fn options(app: State<Shared>, lang: String, auto: bool) -> Result<(), String> {
    let mut app = app.lock().unwrap();
    app.config.options.lang = if lang == "zh" { "zh" } else { "en" }.into();
    app.config.options.auto = auto;
    app.config.preferences().map_err(|e| e.to_string())
}

fn configure(app: &mut App) {
    if app.busy() {
        return;
    }
    app.planes.clear();
    app.notice = if !app.config.can_save_in(&app.config.work) {
        "wrongWork"
    } else if app.config.start().is_err() {
        "setupError"
    } else {
        ""
    }
    .into();
}

#[tauri::command]
fn start(app: State<Shared>) {
    configure(&mut app.lock().unwrap())
}

#[tauri::command]
async fn choose(app: State<'_, Shared>, kind: String) -> Result<(), String> {
    let Some(path) = rfd::AsyncFileDialog::new().pick_folder().await else {
        return Ok(());
    };
    let path = path.path().to_owned();
    let mut app = app.lock().unwrap();
    if kind == "skin" {
        app.enqueue(Some(path), None);
        return Ok(());
    }
    if app.busy() || !matches!(kind.as_str(), "game" | "dcs" | "work") {
        return Ok(());
    }
    if kind == "work" {
        let path = settings::own_folder(path);
        if !app.config.can_save_in(&path) {
            app.notice = "wrongWork".into();
            return Ok(());
        }
        app.engine = Arc::new(process::Engine::new(path.clone()).map_err(|e| e.to_string())?);
        app.config.work = path;
        app.notice.clear();
        if app.config.options.ready {
            configure(&mut app)
        }
        return Ok(());
    }
    if !windows::valid(&kind, &path) {
        app.notice = if kind == "game" {
            "wrongGame"
        } else {
            "wrongDcs"
        }
        .into();
        return Ok(());
    }
    app.notice.clear();
    if kind == "game" {
        app.config.paths.game = path
    } else {
        app.config.paths.dcs = path
    }
    if app.config.options.ready {
        configure(&mut app)
    }
    Ok(())
}

#[tauri::command]
async fn aircraft(app: State<'_, Shared>) -> Result<BTreeMap<String, String>, String> {
    let engine = app.lock().unwrap().engine.clone();
    if app.lock().unwrap().planes.is_empty() {
        let msg = engine
            .run(json!({"op":"list"}), |_, _, _| {})
            .map_err(|e| e.to_string())?;
        let planes = queue::catalog(&msg).map_err(|e| e.to_string())?;
        app.lock().unwrap().planes = planes;
    }
    Ok(app
        .lock()
        .unwrap()
        .planes
        .iter()
        .map(|(k, v)| (k.clone(), v[0].clone()))
        .collect())
}

#[tauri::command]
fn enqueue(app: State<Shared>, paths: Vec<PathBuf>) {
    let mut app = app.lock().unwrap();
    for path in paths {
        app.enqueue(Some(path), None);
    }
}

#[tauri::command]
fn stock(app: State<Shared>, key: String) {
    app.lock().unwrap().enqueue(None, Some(key))
}

#[tauri::command]
async fn action(app: State<'_, Shared>, ident: u64, remove: bool) -> Result<(), String> {
    let mut app = app.lock().unwrap();
    let Some(row) = app.rows.get(&ident) else {
        return Err("missing".into());
    };
    if let Some((folder, record)) = &row.output {
        if !remove {
            if !folder.is_dir() {
                return Err("missing".into());
            }
            return Command::new("explorer.exe")
                .arg(folder)
                .spawn()
                .map(|_| ())
                .map_err(|_| "missing".into());
        }
        if let Some(record) = record {
            install::Receipt::remove(&app.config.saved, record)
                .map_err(|_| "changed".to_string())?;
        }
    } else if row.status != "failed" {
        return Err("changed".into());
    }
    app.rows.remove(&ident);
    Ok(())
}

fn close(app: &Shared) -> bool {
    let (engine, writing, ask, zh) = {
        let a = app.lock().unwrap();
        (
            a.engine.clone(),
            a.writing.clone(),
            a.busy(),
            a.config.options.lang == "zh",
        )
    };
    if ask {
        let message = if zh {
            "还有涂装没完成，停止转换并退出？"
        } else {
            "Stop converting and quit?"
        };
        if rfd::MessageDialog::new()
            .set_title("WT2DCS")
            .set_description(message)
            .set_buttons(rfd::MessageButtons::YesNo)
            .show()
            != rfd::MessageDialogResult::Yes
        {
            return false;
        }
    }
    engine.cancel();
    drop(writing.lock().unwrap());
    true
}

fn main() {
    if std::env::args_os().len() > 1 {
        if std::env::args_os().nth(1).is_some_and(|s| s != "serve") {
            unsafe {
                windows_sys::Win32::System::Console::AttachConsole(
                    windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS,
                );
            }
        }
        if let Err(e) = wt2dcs::command() {
            eprintln!("wt2dcs: {e}");
            std::process::exit(1)
        }
        return;
    }
    if std::env::var_os("WEBVIEW2_USER_DATA_FOLDER").is_none() {
        // The window's own cache goes with the settings. No other thread runs yet.
        let cache = wt2dcs::places().0.with_file_name("window");
        unsafe { std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", cache) }
    }
    let app = match settings::Config::load().and_then(App::new) {
        Ok(app) => app,
        Err(_) => {
            let text = if windows::language() == "zh" {
                "请检查游戏设置和文件夹权限。"
            } else {
                "Check the game settings and folder permissions."
            };
            rfd::MessageDialog::new()
                .set_title("WT2DCS")
                .set_description(text)
                .show();
            return;
        }
    };
    tauri::Builder::default()
        .manage(app)
        .invoke_handler(tauri::generate_handler![
            snapshot, options, start, choose, aircraft, stock, enqueue, action
        ])
        .on_window_event(|win, event| {
            if let WindowEvent::CloseRequested { api, .. } = event
                && !close(&win.state::<Shared>())
            {
                api.prevent_close();
            }
        })
        .run(tauri::generate_context!())
        .expect("WebView2");
}

#[cfg(test)]
mod tests;

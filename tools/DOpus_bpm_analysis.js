// PCG Workspace — launches the installed pcg-workspace command.
//
// Click: open the app with the selection and start analysing right away. One recording opens
// in the Workspace tab; several files (or folders) go to the Run queue and start.
// No selection: just open the app.
//
// Paste into a Directory Opus Script Function (JScript). ES3 syntax.
// Set PCG_WORKSPACE to the full path of pcg-workspace.exe if it is outside PATH.

// Must match pcg.recording.AUDIO_EXTENSIONS (audio/video inputs the analyzer accepts).
var MEDIA_EXTS = [".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif", ".mp4", ".mkv", ".mov"];

function quoteArg(s) {
    return '"' + String(s).replace(/"/g, '""') + '"';
}

/** shell.Popup avoids DOpus.dlg.message 0x8000ffff in some contexts. flags: 16=critical, 48=warn, 64=info */
function popup(shell, text, title, flags) {
    shell.Popup(String(text), 0, String(title), flags == null ? 48 : flags);
}

function isMediaFile(path) {
    var s = String(path).toLowerCase();
    var i;
    for (i = 0; i < MEDIA_EXTS.length; i++) {
        var ext = MEDIA_EXTS[i];
        if (s.length > ext.length && s.substring(s.length - ext.length) === ext) {
            return true;
        }
    }
    return false;
}

/** Selected media files and folders (folders are searched for recordings by the app). */
function collectSelectedPaths(tab, fso) {
    var paths = [];
    if (!tab || tab.selstats.selitems === 0) {
        return paths;
    }
    var en = new Enumerator(tab.selected);
    for (; !en.atEnd(); en.moveNext()) {
        var item = en.item();
        var pathObj = item.realpath;
        pathObj.Resolve();
        var p = String(pathObj);
        if (fso.FolderExists(p) || (fso.FileExists(p) && isMediaFile(p))) {
            paths.push(p);
        }
    }
    return paths;
}

function OnClick(clickData) {
    var tab = clickData.func.sourcetab;
    var shell = new ActiveXObject("WScript.Shell");
    var fso = new ActiveXObject("Scripting.FileSystemObject");

    var launcher = shell.ExpandEnvironmentStrings("%PCG_WORKSPACE%");
    if (launcher === "%PCG_WORKSPACE%") {
        launcher = "pcg-workspace.exe";
    }
    var paths = collectSelectedPaths(tab, fso);
    if (tab && tab.selstats.selitems > 0 && paths.length === 0) {
        popup(shell, "No recording or folder selected.\n\nUse: " + MEDIA_EXTS.join(" "), "PCG Workspace", 48);
        return;
    }

    var cmd = quoteArg(launcher) + " app";
    if (paths.length > 0) {
        cmd += " --analyze";
        var i;
        for (i = 0; i < paths.length; i++) {
            cmd += " " + quoteArg(paths[i]);
        }
    }
    DOpus.Output("PCG Workspace: " + cmd);
    try {
        shell.Run(cmd, 1, false);
    } catch (err) {
        popup(shell, "Cannot run " + launcher + ". Set PCG_WORKSPACE to the installed pcg-workspace.exe path.", "PCG Workspace", 16);
    }
}

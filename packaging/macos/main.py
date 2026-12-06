"""Entry point of the Mac app, OpenWormLabs.app (built by build.sh).

Opened from Finder, it serves OpenWormLabs on this computer and opens it in the browser. The Dock icon stays while it
runs: click it to open the browser again, quit it to stop. The video folder can be chosen with the Mac's own folder
dialog. What is entered and computed goes to ~/OpenWormLabs. Started with arguments, it is the `openwormlabs` command
line: the Run button starts `OpenWormLabs run`, and the pipeline's worker processes start this executable too.
"""

import multiprocessing
import sys


def serve() -> None:
    import threading
    import time
    import webbrowser

    import AppKit
    from Foundation import NSObject
    from PyObjCTools import AppHelper

    from openwormlabs import meta
    from openwormlabs.app import server as web
    from openwormlabs.app.__main__ import free_port, make_server, prepare

    log = meta.outputs_root() / "logs" / "app.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(log, "a", buffering=1, encoding="utf-8")  # no terminal: keep messages here
    app = AppKit.NSApplication.sharedApplication()

    def alert(text: str) -> None:
        a = AppKit.NSAlert.alloc().init()
        a.setMessageText_("OpenWormLabs could not start")
        a.setInformativeText_(f"{text}\n\nDetails are in {log}")
        app.activateIgnoringOtherApps_(True)
        a.runModal()

    try:
        port = free_port(8765)
        prepare()
        server = make_server(port)
    except Exception as e:  # noqa: BLE001 - shown to the user, then quit
        import traceback

        traceback.print_exc()
        alert(str(e))
        return
    url = f"http://127.0.0.1:{port}/"
    print(f"OpenWormLabs, made by Kingsley Chen\nOpen {url}", flush=True)
    waiting: list[threading.Event] = []  # folder dialogs a web page is waiting for

    def run_server() -> None:
        try:
            server.run()
        finally:  # stopped, or could not start: quit the app
            if server.started:
                AppHelper.callAfter(app.terminate_, None)
            else:
                AppHelper.callAfter(lambda: (alert("The web server did not start."), app.terminate_(None)))

    def open_when_ready() -> None:
        while thread.is_alive() and not server.started:
            time.sleep(0.1)
        if server.started:
            webbrowser.open(url)

    def pick_folder() -> str | None:
        """The Mac's folder dialog, shown on the main thread; returns the folder chosen, None if cancelled."""
        done, chosen = threading.Event(), []
        waiting.append(done)

        def show() -> None:
            before = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            panel = AppKit.NSOpenPanel.openPanel()
            panel.setCanChooseFiles_(False)
            panel.setCanChooseDirectories_(True)
            panel.setAllowsMultipleSelection_(False)
            panel.setMessage_("Choose the folder that holds your videos")
            panel.setPrompt_("Choose")

            def finished(response: int) -> None:
                if response == AppKit.NSModalResponseOK:
                    chosen.append(str(panel.URL().path()))
                if before is not None:
                    before.activateWithOptions_(0)  # back to the browser
                done.set()

            # In front of the browser, on the screen space in use: the app has no window to attach the dialog to
            panel.setLevel_(AppKit.NSModalPanelWindowLevel)
            panel.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorMoveToActiveSpace
                                         | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary)
            app.activateIgnoringOtherApps_(True)
            panel.beginWithCompletionHandler_(finished)
            panel.orderFrontRegardless()

        AppHelper.callAfter(show)
        done.wait()
        waiting.remove(done)
        return chosen[0] if chosen else None

    class Delegate(NSObject):
        def applicationDidFinishLaunching_(self, _note):
            threading.Thread(target=open_when_ready, daemon=True).start()

        def applicationShouldHandleReopen_hasVisibleWindows_(self, _app, _visible):  # the Dock icon was clicked
            webbrowser.open(url)
            return False

        def openInBrowser_(self, _sender):
            webbrowser.open(url)

        def applicationDockMenu_(self, _app):
            return dock_menu

        def applicationShouldTerminate_(self, _app):
            server.should_exit = True
            for done in list(waiting):
                done.set()
            thread.join(10)
            return AppKit.NSTerminateNow

    delegate = Delegate.alloc().init()
    app.setDelegate_(delegate)
    menubar, item, menu = AppKit.NSMenu.alloc().init(), AppKit.NSMenuItem.alloc().init(), AppKit.NSMenu.alloc().init()
    menu.addItemWithTitle_action_keyEquivalent_("Open in Browser", "openInBrowser:", "o").setTarget_(delegate)
    menu.addItem_(AppKit.NSMenuItem.separatorItem())
    menu.addItemWithTitle_action_keyEquivalent_("Quit OpenWormLabs", "terminate:", "q")
    item.setSubmenu_(menu)
    menubar.addItem_(item)
    app.setMainMenu_(menubar)
    dock_menu = AppKit.NSMenu.alloc().init()
    dock_menu.addItemWithTitle_action_keyEquivalent_("Open in Browser", "openInBrowser:", "").setTarget_(delegate)

    web.pick_folder = pick_folder
    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    AppHelper.runEventLoop()


def main() -> None:
    multiprocessing.freeze_support()  # a pipeline worker process: run its task and exit
    args = [a for a in sys.argv[1:] if not a.startswith("-psn_")]  # older macOS adds a process serial number
    if args:
        from openwormlabs.__main__ import main as cli

        cli(args)
    else:
        serve()


if __name__ == "__main__":
    main()

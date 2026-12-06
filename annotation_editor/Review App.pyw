# Double-click this file to open the review app without a console window.
# (.pyw files run with pythonw.exe, which has no terminal.)
# If the app cannot start, a message box explains why and the full error is
# written to review_app_error.txt.
import os
import sys
import traceback

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())


def show_error(text: str) -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "NSL Review App", 0x10)
    except Exception:
        pass


try:
    import review_app
    review_app.main()
except SystemExit:
    raise
except Exception as exc:
    with open("review_app_error.txt", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
    if isinstance(exc, ImportError):
        show_error("A required package is missing:\n\n%s\n\nDouble-click setup.bat once, then try again." % exc)
    else:
        show_error("The review app stopped with an error:\n\n%s\n\nDetails: review_app_error.txt" % exc)
    raise

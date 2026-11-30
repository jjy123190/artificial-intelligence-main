"""Export one DOCX using a dedicated hidden Word instance."""
import sys
from pathlib import Path
import pythoncom
from win32com.client import DispatchEx
import fitz

def export(docx,pdf):
    docx,pdf=Path(docx).resolve(),Path(pdf).resolve()
    pythoncom.CoInitialize();app=None;document=None
    try:
        app=DispatchEx('Word.Application');app.Visible=False;app.DisplayAlerts=0;app.AutomationSecurity=3
        document=app.Documents.Open(str(docx),False,True)
        document.Fields.Update();document.Repaginate()
        document.ExportAsFixedFormat(str(pdf),17)
    finally:
        if document is not None:
            try:document.Close(0)
            except Exception as e:print('Word document cleanup:',type(e).__name__)
        if app is not None:
            try:app.Quit()
            except Exception as e:print('Word instance cleanup:',type(e).__name__)
        document=None;app=None;pythoncom.CoUninitialize()
    with fitz.open(pdf) as check:
        if len(check)<10 or not all(p.get_text().strip() for p in check):raise ValueError('PDF content validation failed')
        print('Exported pages:',len(check))

if __name__=='__main__':export(*sys.argv[1:3])

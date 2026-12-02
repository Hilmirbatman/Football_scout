"""Execute every cell in the focused club recruitment appendix."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
path=root/'club_recruitment_appendix.ipynb'
nb=nbformat.read(path,as_version=4)
NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(nb,path)
print('Club notebook executed:',sum(c.cell_type=='code' for c in nb.cells),'code cells',flush=True)

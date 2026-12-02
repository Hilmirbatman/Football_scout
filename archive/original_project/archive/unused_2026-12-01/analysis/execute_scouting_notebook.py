"""Execute the appendix with its Python 3 kernel and persist real cell outputs."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
path=root/'scouting_appendix.ipynb'
nb=nbformat.read(path,as_version=4)
NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(nb,path)
print('Notebook executed:',sum(c.cell_type=='code' for c in nb.cells),'code cells')

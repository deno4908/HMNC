"""Build a normal Python notebook with live Matplotlib plotting cells.

No ZIP, Base64 payload or virtual module loader is used by the notebook.
Plain numeric inputs are retained in notebook metadata for single-file use.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import joblib
import nbformat
import numpy as np
import pandas as pd

from reporting.notebook_plots import PLOTS, plot_cell
from src.common import Config, balanced_weights, jsonable, save_json, sha256, stratified_subset
from src.data_prep import FEATURES, prepare_data
from src.experiments import network, transform_test
from src.features import fisher_scores
from src.perceptron import Perceptron


SOURCE_ORDER = ['__init__', 'common', 'data_prep', 'features', 'optim_linear',
                'mlp', 'perceptron', 'evaluate', 'hand_calc', 'artifacts', 'experiments', 'documents']

SETUP = '''%matplotlib inline
from pathlib import Path
from io import StringIO
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, JSON
from threadpoolctl import threadpool_limits

ROOT = Path.cwd()
GROUP, SEED = 6, 2032
RESULT_DIR = ROOT / 'results' / 'N06'
pd.set_option('display.max_columns', 20)
pd.set_option('display.precision', 6)
plt.rcParams.update({'figure.dpi':100, 'font.size':10, 'axes.grid':True, 'grid.alpha':0.2})
print('Nhóm', GROUP, '— SEED', SEED)
'''

DATA = '''# Đọc CSV/JSON thông thường. Nếu mở riêng notebook, dùng bản số liệu
# dạng văn bản đã lưu kèm trong chính tệp này; không giải nén hay giải mã ảnh.
def load_numeric_snapshot():
    filename = 'HMNC_N06_Matplotlib.ipynb'
    candidates = [Path(globals().get('__vsc_ipynb_file__', filename)), ROOT/filename]
    candidates.extend(ROOT.glob('*.ipynb'))
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        saved = json.loads(path.read_text(encoding='utf-8'))
        info = saved.get('metadata', {}).get('hmnc', {})
        if info.get('group') == GROUP and info.get('format') == 'plain-numeric-v1':
            return info['numeric_inputs']
    raise FileNotFoundError('Lưu notebook và chọn kernel tại thư mục chứa file .ipynb này.')

numeric_inputs = load_numeric_snapshot()
table_cache = {}

def read_table(name):
    if name not in table_cache:
        path = RESULT_DIR / 'tables' / (name+'.csv')
        table_cache[name] = (pd.read_csv(path, float_precision='round_trip') if path.exists()
                            else pd.read_csv(StringIO(numeric_inputs['tables'][name]), float_precision='round_trip'))
    return table_cache[name]

def read_result(name):
    path = RESULT_DIR / (name+'.json')
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else numeric_inputs['results'][name]

def read_doc_table(name):
    return pd.read_csv(StringIO(numeric_inputs['docs'][name]))

def show_table(name, rows=12):
    frame = read_table(name)
    display(frame.head(rows))
    if len(frame)>rows:
        print(f'Hiển thị {rows}/{len(frame)} dòng. Bảng đầy đủ: read_table({name!r})')

def show_json(name):
    display(JSON(read_result(name), expanded=False))

plot_data = numeric_inputs['plot_data']
train_plot = pd.read_csv(StringIO(plot_data['train_plot_csv']), float_precision='round_trip')
validation_scores = pd.read_csv(StringIO(plot_data['validation_scores_csv']), float_precision='round_trip')
test_predictions = read_table('test_predictions')
print('Đã đọc số liệu. Các ô sau dùng Matplotlib để vẽ lại toàn bộ hình.')
'''

TRAINING = '''# Chỉ bật khi chủ động muốn chạy lại đầy đủ thí nghiệm.
# Tải dữ liệu gốc nếu thiếu; không ghi đè kết quả đã có.
RUN_TRAINING = False
if RUN_TRAINING:
    from datetime import datetime
    data_path = ROOT / 'data' / 'creditcard.csv'
    if not data_path.exists():
        data_path = download(data_path.parent)
    splits = prepare_data(data_path)
    cfg = Config(GROUP)
    destination = ROOT / 'results' / ('N06_tu_notebook_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    destination.mkdir(parents=True, exist_ok=False)
    out = Artifacts(destination)
    with threadpool_limits(cfg.threads):
        trained = train_validation(splits, cfg, out)
        # Mọi cấu hình và ngưỡng đã được chọn bằng validation ở trên.
        save_json(destination/'frozen_choices_notebook.json', {'settings':trained['settings'], 'thresholds':trained['thresholds']})
        final_results = final_evaluation(splits, trained, cfg, out)
        save_json(destination/'final_manifest.json', final_results)
    print('Kết quả lượt huấn luyện mới:', destination)
    print('Các hình phía trên vẫn thể hiện lượt kết quả chính thức N06 đã lưu.')
else:
    print('Đang vẽ lại từ số liệu đã lưu; chưa huấn luyện lại mô hình chính.')
'''


def ordinary_source(path):
    """Remove package wiring, preserving actual algorithm statements/comments."""
    text = path.read_text(encoding='utf-8')
    lines = text.splitlines(keepends=True)
    remove, lazy_imports = set(), []
    tree = ast.parse(text)
    for node in tree.body:
        remove_node = False
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or '').startswith('src.') or node.module == '__future__':
                remove_node = True
            elif (node.module or '').startswith('reporting.'):
                lazy_imports.append(''.join(lines[node.lineno-1:node.end_lineno]).rstrip())
                remove_node = True
        elif isinstance(node, ast.If) and '__name__' in ast.unparse(node.test):
            remove_node = True
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute) and ast.unparse(call.func) == 'matplotlib.use':
                remove_node = True  # notebook uses the standard inline backend
        if remove_node:
            remove.update(range(node.lineno-1,node.end_lineno))
    output = ''.join(line for i,line in enumerate(lines) if i not in remove)
    if lazy_imports:
        # Document export is optional and needs the original reporting assets.
        target = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_documents')
        original_start = lines[target.body[0].lineno-1]
        imports = ''.join('    '+line+'\n' for statement in lazy_imports for line in statement.splitlines())
        output = output.replace(original_start,imports+original_start,1)
    ast.parse(output)
    return '# Nguồn: '+path.as_posix().split('/')[-1]+' — các import nội bộ đã gộp vào các ô trước.\n'+output


def numeric_inputs(root, result, cfg):
    """Extract measured numbers; never change source models, thresholds or test."""
    split = prepare_data(root/'data'/'creditcard.csv')
    state = joblib.load(result/'trained_state.joblib')
    train, validation = split.train, split.validation
    transformed = transform_test(state['transforms'],validation,train.Time.to_numpy())
    scores = pd.DataFrame({'Class':validation.Class.to_numpy(),'Amount':validation.Amount.to_numpy()})
    for name in ['Logistic','MLP']:
        variant, model = state['models'][name]
        scores[name] = model.predict_proba(transformed[variant])
    for name in ['Weighted_BCE','Undersampling','Oversampling']:
        variant, model = state['models']['R3_'+name]
        scores[name] = model.predict_proba(transformed[variant])
    beta = state['resampling_beta']
    ps = scores.Undersampling.to_numpy()
    scores['Undersampling_corrected'] = beta*ps/(beta*ps-ps+1)
    # Original B4.4 used separate 2-D models on the same auxiliary train subset.
    # Recreate that fixed illustration only; do not refit any final model.
    y = train.Class.to_numpy()
    X = state['transforms']['original_scaler'].transform(train[FEATURES])
    aux = stratified_subset(y,cfg.aux_size,cfg.rng(101))
    Xa, ya = X[aux], y[aux]
    columns = np.argsort(-fisher_scores(Xa,ya),kind='stable')[:2]
    points = Xa[:,columns]
    with __import__('threadpoolctl').threadpool_limits(cfg.threads):
        pocket = Perceptron(epochs=min(cfg.epochs,20),seed=cfg.seed,pocket=True).fit(points,ya)
        net = network(cfg,state['settings']).fit(points,ya,balanced_weights(ya))
    selected_net = state['models']['MLP'][1]
    values = dict(
        train_plot_csv=train[['Class','Amount','Time']].to_csv(index=False,float_format='%.17g'),
        train_correlation=train[FEATURES].corr().to_numpy(),
        validation_scores_csv=scores.to_csv(index=False,float_format='%.17g'),
        pca_eigenvalues=state['transforms']['pca'].eigenvalues_,
        selected_mlp_sizes=[selected_net.weights_[0].shape[0]]+[w.shape[1] for w in selected_net.weights_],
        decision_2d=dict(points=points,labels=ya,features=[FEATURES[i] for i in columns],
                         pocket_weights=pocket.w_,mlp_weights=net.weights_,mlp_biases=net.biases_,activation=net.activation))
    tables = {p.stem:p.read_text(encoding='utf-8-sig') for p in sorted((result/'tables').glob('*.csv'))}
    results = {p.stem:json.loads(p.read_text(encoding='utf-8')) for p in sorted(result.glob('*.json'))}
    docs = {p.stem:p.read_text(encoding='utf-8-sig') for p in sorted((root/'docs').glob('*.csv'))}
    b7_path=root/'deliverables'/f'N{cfg.group:02d}'/f'HMNC_B7_N{cfg.group:02d}_SoLieuVaKiemTra.json'
    return jsonable(dict(tables=tables,results=results,docs=docs,plot_data=values,
        worked_b7=json.loads(b7_path.read_text(encoding='utf-8')) if b7_path.exists() else {},
        requirements=(root/'requirements-notebook.txt').read_text(encoding='utf-8')+'\n'+(root/'requirements.txt').read_text(encoding='utf-8')))


def build_plain(root, group=6):
    root=Path(root).resolve()
    cfg=Config(group)
    result=root/'results'/f'N{group:02d}'
    sections=json.loads((root/'reporting'/'notebook_sections.json').read_text(encoding='utf-8'))
    print('Preparing numeric inputs and the fixed training-only 2-D illustration...',flush=True)
    inputs=numeric_inputs(root,result,cfg)
    cells=[]
    def md(text): cells.append(nbformat.v4.new_markdown_cell(text))
    def code(text,**kwargs): cells.append(nbformat.v4.new_code_cell(text,**kwargs))
    md(f'''# NHÓM {group:02d} — BẢN VẼ BẰNG MATPLOTLIB

**Tệp: `HMNC_N{group:02d}_Matplotlib.ipynb` · Python thông thường · 27 biểu đồ có mã vẽ.**

**Đề 1 · SEED={cfg.seed} · NumPy + pandas + Matplotlib.**

Notebook chứa mã Python thông thường. **Mỗi biểu đồ có mã vẽ trực tiếp** (`plt.plot`, `bar`, `hist`, `imshow`, `contourf`) và kết quả hiển thị bên dưới. Có thể sửa màu, tiêu đề, trục và chạy lại ô để thấy thay đổi.

**A:** mã nguồn đã gộp từ đủ 12 tệp `src`; **B:** công thức, bảng và các ô vẽ theo yêu cầu báo cáo; **C:** các bảng/hình còn lại; **D:** tùy chọn chạy lại huấn luyện đầy đủ.

Các hình được dựng lại từ **số liệu đo được**, không đọc ảnh PNG có sẵn. Các bảng CSV, điểm dự đoán và một số dữ liệu cần vẽ được lưu kèm dạng số/văn bản trong notebook để mở riêng một tệp vẫn chạy được. Không có gói ZIP/Base64 hoặc bộ nạp module tự chế.

Chọn Python 3.12 → **Run All**. Mặc định vẽ lại hình và kiểm tra số; chưa huấn luyện lại mô hình chính. Ô huấn luyện đầy đủ nằm ở D và cần dữ liệu ULB gốc. Dự án chỉ giữ một notebook chính; mã nguồn gốc trong `src/` được giữ lại.
''')
    code(SETUP.replace('GROUP, SEED = 6, 2032',f'GROUP, SEED = {group}, {cfg.seed}').replace("ROOT / 'results' / 'N06'",f"ROOT / 'results' / 'N{group:02d}'"))
    md('## A. Mã nguồn Python đã gộp\n\nCác ô sau định nghĩa trực tiếp hàm và lớp. Import giữa các tệp `src` đã được bỏ vì chúng cùng nằm trong notebook; công thức cập nhật được giữ nguyên. Chạy lần lượt từ trên xuống. Phần xuất Word/slide vẫn dùng tài nguyên `reporting/` của dự án khi chủ động gọi.')
    source_paths=[]
    for stem in SOURCE_ORDER:
        path=root/'src'/f'{stem}.py'
        relative=path.relative_to(root).as_posix()
        md('### '+relative)
        code(ordinary_source(path),metadata={'hmnc_source_path':relative})
        source_paths.append(relative)
    md('### Tải dữ liệu gốc khi cần huấn luyện lại\n\nHàm này chỉ tải khi chủ động chạy phần D và chưa có `creditcard.csv`.')
    code(ordinary_source(root/'data'/'download_data.py'))
    md('### Đọc số liệu phục vụ vẽ hình\n\nƯu tiên các CSV/JSON trong `results/N06/`. Khi mở riêng notebook, dùng bản số liệu thông thường đã lưu kèm. Các ô vẽ ở B trực tiếp dùng NumPy, pandas và Matplotlib.')
    code(DATA.replace('HMNC_N06_Matplotlib.ipynb',f'HMNC_N{group:02d}_Matplotlib.ipynb'))
    md('''## B. Kết quả, bảng, hình và công thức

Mỗi ô vẽ có **đọc dữ liệu → xử lý bằng NumPy/pandas → gọi Matplotlib → `plt.show()`**.
Ví dụ: sửa `color`, `title`, `figsize` hoặc nhãn trục rồi chạy lại ô đó. Không cần tìm hoặc giải mã một chuỗi ký tự nào.

| Mục | Cần xem và nhận xét |
|---|---|
| 1 — B1 | Mất cân bằng nhãn, Amount, Time, tương quan và cách chia tập |
| 2–3 — B2/B3/B4 | Loss của GD/SGD/momentum, eta, PLA/Pocket và vùng quyết định |
| 4 — B6 | Fisher, biến mới, PCA/LDA và so sánh các bộ đặc trưng |
| 5 — B5 | MLP, gradient, khởi tạo, learning curve và các cấu hình chưa đạt |
| 6–9 — R1–R4 | PR/ROC, chi phí, hiệu chỉnh xác suất và thiếu nhãn |
| 10–11 — B9/B7 | FP/FN và tính toán đối chiếu |

AP càng lớn càng tốt; loss càng nhỏ càng tốt. Precision là tỷ lệ gian lận trong các cảnh báo; Recall là tỷ lệ gian lận được phát hiện. Giữ cả các lần thử chưa đạt để giải thích nguyên nhân.
''')
    shown_figures,shown_tables,shown_json=set(),set(),set()
    def replace_plot(match):
        name=match.group(1)
        shown_figures.add(name)
        return plot_cell(name).rstrip()
    for index,cell in enumerate(sections):
        if index in (0,1): continue
        source=cell['source']
        if cell['cell_type']=='markdown':
            if source.startswith(('## 0. Chạy lại toàn bộ','## 13. Thực hành')): continue
            md(source)
            continue
        if source.startswith(('RUN_PIPELINE = False','RUN_EXTRA_TRIAL = False')): continue
        if "scope = ROOT / 'docs'" in source:
            source="display(read_doc_table('pham_vi_noi_dung'))"
        elif "catalog = ROOT / 'docs'" in source:
            source="display(read_doc_table('danh_muc_bao_cao'))\nshow_json('run_manifest')\nshow_json('research_answers')"
        elif "review_path = ROOT / 'docs'" in source:
            source="display(read_doc_table('ra_soat_lai_slide'))\nshow_json('slide_review_notes')"
        shown_tables.update(re.findall(r"show_table\('([^']+)'",source))
        shown_json.update(re.findall(r"show_json\('([^']+)'",source))
        names=re.findall(r"show_figure\('([^']+)'\)",source)
        source=re.sub(r"show_figure\('([^']+)'\)",replace_plot,source)
        code(source,metadata={'hmnc_plot_names':names} if names else {})
    md('## C. Các biểu đồ và bảng còn lại\n\nCác hình dưới đây cũng được vẽ lại bằng mã Python. Những bảng dài hiển thị 12 dòng đầu; dùng `read_table(tên_bảng)` để lấy đủ dòng.')
    for name in sorted(PLOTS):
        if name not in shown_figures:
            md('### '+name)
            code(plot_cell(name),metadata={'hmnc_plot_names':[name]})
            shown_figures.add(name)
    for name in sorted(inputs['tables']):
        if name not in shown_tables:
            md('### '+name)
            code(f"show_table({name!r})")
    for name in sorted(inputs['results']):
        if name not in shown_json:
            md('### '+name)
            code(f"show_json({name!r})")
    md('### B7 — Kiểm tra số của bản giải mẫu\n\nBản Word chi tiết và bản Phụ lục A 4 trang có công thức và giá trị thay vào. Dưới đây kiểm tra gradient Logistic/MLP trong chính các lớp đã gộp ở A; nhóm vẫn cần kiểm tra và giải thích được bài giải.')
    code('''worked = numeric_inputs['worked_b7']
display(pd.DataFrame(worked['checks']))
sample = read_result('Phu_luc_A_computed_reference')
x = np.asarray(sample['samples']); y = np.asarray(sample['labels'])
loss, dw, db = logistic_loss_grad(x,y,np.zeros(2),0)
assert np.max(np.abs(np.r_[dw,db]-sample['logistic']['gradient'])) <= 1e-10
tiny = MLP(hidden=(2,),activation='sigmoid',l2=0).initialize(2)
tiny.weights_ = [np.array([[.2,-.3],[.4,.1]]).T, np.array([[.5],[-.6]])]
tiny.biases_ = [np.zeros(2),np.zeros(1)]
checks = tiny.gradient_check(x[:1],y[:1])
assert all(row['passed'] for row in checks)
display(pd.DataFrame(checks))
''')
    md('## D. Chạy lại huấn luyện đầy đủ — tùy chọn\n\nĐổi `RUN_TRAINING=True` khi chủ động chạy lại với dữ liệu gốc. Phần A chứa các thuật toán NumPy thật; lệnh dưới gọi trực tiếp các hàm đó. Kết quả mới ghi vào thư mục riêng để giữ nguyên lượt N06 chính thức.')
    code(TRAINING)
    md('### Môi trường và nguồn số liệu\n\nCác bảng/điểm dự đoán là kết quả đã lưu từ nhóm 06, không được coi là vừa huấn luyện lại khi chỉ chạy các ô vẽ. Hình vùng quyết định dùng mô hình minh họa hai biến học riêng trên cùng mẫu train, không chọn bằng test. Các hình mới giữ số liệu gốc, có nhãn/trục bằng tiếng Việt.')
    code("print(numeric_inputs['requirements'])\nprint('Đã vẽ lại 27 hình bằng Matplotlib; nguồn số liệu: kết quả N06.')")
    metadata={'kernelspec':{'display_name':'Python 3 — HMNC / Matplotlib','language':'python','name':'python3'},
              'language_info':{'name':'python','version':'3.12.10'},
              'hmnc':{'group':group,'seed':cfg.seed,'format':'plain-numeric-v1','src_files':source_paths,
                      'numeric_inputs':inputs,'plotting':'live Matplotlib; no pre-rendered input PNG'}}
    notebook=nbformat.v4.new_notebook(cells=cells,metadata=metadata)
    nbformat.validate(notebook)
    destination=root/f'HMNC_N{group:02d}_Matplotlib.ipynb'
    nbformat.write(notebook,destination)
    return destination


def execute_plain(root,group=6):
    if sys.platform=='win32':
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    from nbclient import NotebookClient
    root=Path(root).resolve()
    keep=[*sorted((root/'src').glob('*.py')),
          root/'results'/f'N{group:02d}'/'trained_state.joblib',root/'results'/f'N{group:02d}'/'test_predictions_full_precision.npz']
    before={str(p.relative_to(root)):sha256(p) for p in keep}
    start=time.perf_counter()
    path=build_plain(root,group)
    notebook=nbformat.read(path,as_version=4)
    with tempfile.TemporaryDirectory(prefix='hmnc_matplotlib_') as isolated:
        copied=Path(isolated)/path.name
        shutil.copy2(path,copied)
        NotebookClient(notebook,timeout=240,kernel_name='python3',allow_errors=False,
                       resources={'metadata':{'path':isolated}}).execute()
        unexpected=[str(p.relative_to(isolated)) for p in Path(isolated).rglob('*') if p.is_file() and p!=copied]
        if unexpected: raise AssertionError('Unexpected files: '+str(unexpected))
    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    cells=[c for c in notebook.cells if c.cell_type=='code']
    outputs=[o for c in cells for o in c.outputs]
    plots=[name for c in cells for name in c.metadata.get('hmnc_plot_names',[])]
    pngs=sum('image/png' in o.get('data',{}) for o in outputs)
    assert set(plots)==set(PLOTS) and len(plots)==pngs==27
    assert all(not c.source.startswith('%%hmnc_module') for c in cells)
    assert all('HMNC_RESULTS_ZIP' not in c.source and 'b64decode' not in c.source for c in cells)
    after={str(p.relative_to(root)):sha256(p) for p in keep}
    assert before==after,'Original source/models/notebook changed'
    save_json(root/'deliverables'/f'N{group:02d}'/'combined_notebook_manifest.json',{
        'group':group,'seed':2026+group,'notebook':path.name,'notebook_sha256':sha256(path),'bytes':path.stat().st_size,
        'src_files':12,'source_style':'ordinary Python cells; no virtual module magic',
        'plot_source':'Matplotlib computations from numeric data; no input PNG images',
        'live_matplotlib_plots':len(plots),'embedded_png_images':pngs,'embedded_result_csvs':len(notebook.metadata.hmnc.numeric_inputs.tables),
        'embedded_storage':'plain numeric/CSV/JSON metadata; no compressed or encoded archive',
        'code_cells':len(cells),'executed_code_cells':sum(c.execution_count is not None for c in cells),
        'errors':sum(o.output_type=='error' for o in outputs),'standalone_run_verified':True,
        'verification_working_directory':'temporary directory containing only this notebook',
        'original_files_preserved':before==after,'preserved_sha256':after,'seconds':time.perf_counter()-start,
        'figure_names':plots,'final_models_retrained':False,
        'illustration_recreated':'Only the pre-specified 2-D train-only Pocket/MLP illustration was refitted with original settings.'})
    print(f'Executed {len(cells)} ordinary Python cells, {pngs} live Matplotlib plots: {path}',flush=True)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',type=int,required=True)
    parser.add_argument('--build-only',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    print(build_plain(root,args.group) if args.build_only else execute_plain(root,args.group))

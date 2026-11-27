"""Readable Matplotlib cells, inserted directly into the report notebook."""

PLOTS = {}

PLOTS['Hinh_1_1_labels'] = '''# Đếm nhãn trên train rồi vẽ cột bằng Matplotlib.
counts = train_plot['Class'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Hợp lệ', 'Gian lận'], counts, color=['#2171b5', '#d95f0e'])
ax.set(yscale='log', ylabel='Số giao dịch (thang log)', title='Mất cân bằng nhãn trên train')
for i, count in enumerate(counts):
    ax.text(i, count, f'{count:,}', ha='center', va='bottom')
'''

PLOTS['Hinh_1_2_amount'] = '''# Amount lớn vẫn được giữ; dùng log1p để nhìn phân bố rõ hơn.
fig, ax = plt.subplots(figsize=(7, 4))
groups = [np.log1p(train_plot.loc[train_plot.Class == c, 'Amount']) for c in (0, 1)]
ax.boxplot(groups, tick_labels=['Hợp lệ', 'Gian lận'], showfliers=False)
ax.set(ylabel='ln(1 + Amount)', title='Phân bố Amount theo nhãn trên train')
'''

PLOTS['Hinh_1_3_time_density'] = '''# Time là số giây tương đối; không suy ra giờ địa phương.
hours = np.arange(49)
counts, edges = np.histogram(train_plot.Time / 3600, bins=hours)
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(edges[:-1], counts, width=0.95)
ax.set(xlabel='Giờ kể từ giao dịch đầu', ylabel='Số giao dịch mỗi giờ', title='Mật độ giao dịch trên train')
'''

PLOTS['Hinh_1_4_correlation'] = '''# Ma trận Pearson được tính từ toàn bộ 30 biến gốc của train.
corr = pd.DataFrame(plot_data['train_correlation'], index=FEATURES, columns=FEATURES)
fig, ax = plt.subplots(figsize=(10, 8))
heatmap = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=7)
ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
ax.set_title('Tương quan đặc trưng trên train')
fig.colorbar(heatmap, ax=ax, label='Pearson r')
'''

PLOTS['Hinh_1_5_pipeline'] = '''# Sơ đồ quy trình cũng được vẽ bằng Matplotlib.
from matplotlib.patches import FancyBboxPatch
boxes = [(.3, 4.6, 2.1, .9, 'ULB gốc\\nKiểm tra / loại trùng', '#e5eef6'),
         (3.1, 4.6, 2.2, .9, 'Sắp theo Time\\nChia 60 / 20 / 20', '#e5eef6'),
         (.3, 2.6, 2.1, 1.1, 'TRAIN\\nHọc biến đổi\\nHọc trọng số', '#d8f0e4'),
         (3.1, 2.6, 2.2, 1.1, 'VALIDATION\\nChọn cấu hình\\nChọn ngưỡng', '#fff0ce'),
         (6.4, 2.6, 2.5, 1.1, 'KHÓA\\nCấu hình\\nTrọng số / ngưỡng', '#eee3f7'),
         (6.4, .5, 2.5, 1.1, 'TEST\\nĐánh giá cuối\\nCI và phân tích lỗi', '#f9dcd5')]
fig, ax = plt.subplots(figsize=(11, 6))
ax.set(xlim=(0, 10), ylim=(0, 6)); ax.axis('off')
for x, y, w, h, label, colour in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08', facecolor=colour, edgecolor='#52677c'))
    ax.text(x+w/2, y+h/2, label, ha='center', va='center')
for start, end in [((2.45,5.05),(3.05,5.05)), ((3.7,4.5),(1.3,3.8)),
                   ((4.2,4.5),(4.2,3.8)), ((2.5,3.15),(3,3.15)),
                   ((5.4,3.15),(6.3,3.15)), ((7.65,2.5),(7.65,1.7))]:
    ax.annotate('', xy=end, xytext=start, arrowprops={'arrowstyle':'->', 'lw':1.5})
ax.text(.3, .75, 'Test chỉ đánh giá cấu hình đã khóa.\\nKhông dùng test để chọn lại mô hình.', color='#9d2d18')
'''

PLOTS['Hinh_2_1_activation_derivatives'] = '''# Tự tính hàm kích hoạt và đạo hàm, không cần ảnh có sẵn.
z = np.linspace(-7, 7, 400)
functions = [('sigmoid', sigmoid(z), sigmoid(z)*(1-sigmoid(z))),
             ('tanh', np.tanh(z), 1-np.tanh(z)**2),
             ('ReLU', np.maximum(z, 0), (z > 0).astype(float))]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, value, derivative in functions:
    axes[0].plot(z, value, label=name)
    axes[1].plot(z, derivative, label=name)
axes[0].set(xlabel='z', ylabel='Hàm kích hoạt', title='Các hàm kích hoạt')
axes[1].set(xlabel='z', ylabel='Đạo hàm', title='Bão hòa và gradient')
axes[0].legend(); axes[1].legend()
'''

PLOTS['Hinh_3_1_pca_variance'] = '''# Trị riêng từ PCA đã fit trên train, không fit lại bằng test.
eigenvalues = np.asarray(plot_data['pca_eigenvalues'])
ratios = eigenvalues / eigenvalues.sum()
k95 = int(np.searchsorted(np.cumsum(ratios), 0.95)+1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(np.arange(1, len(ratios)+1), ratios, label='Từng PC')
ax.plot(np.arange(1, len(ratios)+1), np.cumsum(ratios), 'o-', label='Tích lũy')
ax.axhline(0.95, color='red', linestyle='--', label=f'95%, k={k95}')
ax.set(xlabel='Thành phần chính', ylabel='Tỷ lệ phương sai', title='Phương sai giải thích PCA')
ax.legend()
'''

PLOTS['Hinh_3_2_fisher_ranking'] = '''ranking = read_table('Bang_3_2_fisher_ranking').head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(ranking.feature, ranking.Fisher, color='#2171b5')
ax.set(xlabel='Fisher trên train', title='15 đặc trưng có Fisher cao nhất')
'''

PLOTS['Hinh_3_3_amount_before_after'] = '''# Vẽ histogram trực tiếp từ Amount của train.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for label, colour in [(0, '#2171b5'), (1, '#d95f0e')]:
    amount = train_plot.loc[train_plot.Class == label, 'Amount'].to_numpy()
    axes[0].hist(amount, bins=60, histtype='step', density=True, color=colour, label=str(label))
    axes[1].hist(np.log1p(amount), bins=60, histtype='step', density=True, color=colour, label=str(label))
axes[0].set(xlabel='Amount', ylabel='Mật độ', title='Trước biến đổi, giữ đuôi lớn')
axes[1].set(xlabel='ln(1 + Amount)', ylabel='Mật độ', title='Sau biến đổi log1p')
axes[0].legend(title='Class'); axes[1].legend(title='Class')
'''

PLOTS['Hinh_4_1_optimizers'] = '''history = read_table('Bang_4_2_optimizer_histories')
fig, ax = plt.subplots(figsize=(8, 4))
for name in ['gd', 'sgd', 'mini_batch', 'momentum']:
    part = history[history.experiment == name]
    ax.plot(part.updates, part.loss, label=name)
ax.set(xlabel='Số cập nhật tham số', ylabel='BCE có trọng số + L2', title='So sánh các bộ tối ưu')
ax.legend()
'''

PLOTS['Hinh_4_2_learning_rates'] = '''history = read_table('Bang_4_2_optimizer_histories')
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for normalized, ax in zip([False, True], axes):
    for eta in [0.001, 0.01, 0.1, 1.0]:
        part = history[history.experiment == f'zscore={normalized}, eta={eta}']
        ax.plot(part.updates, np.minimum(part.loss, 1e6), label=str(eta))
    ax.set(xlabel='Số cập nhật GD', ylabel='Loss (cắt hiển thị tại 10⁶)', yscale='log',
           title='Có z-score' if normalized else 'Chưa z-score')
    ax.legend(title='η')
'''

PLOTS['Hinh_4_3_pla_pocket'] = '''history = read_table('Bang_4_5_pla_histories')
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for normalized, ax in zip([False, True], axes):
    part = history[history.normalised == normalized]
    means = part.groupby('epoch')[['errors', 'pocket_errors']].mean()
    ax.plot(means.index, means.errors, label='PLA cuối epoch')
    ax.plot(means.index, means.pocket_errors, label='Pocket tốt nhất')
    ax.set(xlabel='Epoch', ylabel='Số lỗi train trung bình', title='Có z-score' if normalized else 'Đơn vị gốc')
    ax.legend()
'''

PLOTS['Hinh_4_4_decision_regions'] = '''# Forward trên lưới bằng các mô hình minh họa 2 biến đã fit trên train.
# Đây là mô hình minh họa riêng, không phải huấn luyện/chọn lại mô hình test.
example = plot_data['decision_2d']
points, labels = np.asarray(example['points']), np.asarray(example['labels'])
limits = np.quantile(points, [0.01, 0.99], axis=0)
xx, yy = np.meshgrid(np.linspace(limits[0,0]-.2, limits[1,0]+.2, 130),
                     np.linspace(limits[0,1]-.2, limits[1,1]+.2, 130))
grid = np.c_[xx.ravel(), yy.ravel()]
pocket_scores = np.c_[grid, np.ones(len(grid))] @ np.asarray(example['pocket_weights'])
activation = grid
for i, (weight, bias) in enumerate(zip(example['mlp_weights'], example['mlp_biases'])):
    preactivation = activation @ np.asarray(weight) + np.asarray(bias)
    if i == len(example['mlp_weights'])-1 or example['activation'] == 'sigmoid':
        activation = sigmoid(preactivation)
    elif example['activation'] == 'tanh':
        activation = np.tanh(preactivation)
    else:
        activation = np.maximum(preactivation, 0)
mlp_scores = activation.ravel()-0.5
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, score, title in [(axes[0], pocket_scores, 'Pocket: g ≥ 0'), (axes[1], mlp_scores, 'MLP: p ≥ 0,5')]:
    ax.contourf(xx, yy, (score.reshape(xx.shape) >= 0).astype(float), levels=[-.5,.5,1.5],
                alpha=.25, colors=['#3288bd', '#d53e4f'])
    ax.scatter(points[labels == 0,0], points[labels == 0,1], s=2, alpha=.12, c='#3288bd')
    ax.scatter(points[labels == 1,0], points[labels == 1,1], s=12, c='#d53e4f', label='Gian lận')
    ax.set(xlim=(xx.min(),xx.max()), ylim=(yy.min(),yy.max()),
           xlabel=example['features'][0]+' (z-score)', ylabel=example['features'][1]+' (z-score)', title=title)
'''

PLOTS['Hinh_4_5_momentum_contours'] = '''# Hàm minh họa trong slide, không phải loss của mô hình ULB.
history = read_table('Bang_4_12_momentum_math_history')
xx, yy = np.meshgrid(np.linspace(-10.5, 2.5, 180), np.linspace(-3.2, 3.2, 180))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].contour(xx, yy, .1*xx**2+2*yy**2, levels=np.geomspace(.01,30,15), colors='#acb9c5', linewidths=.6)
for gamma, part in history.groupby('gamma', sort=False):
    axes[0].plot(part.x, part.y, '.-', markersize=3, label=f'γ={gamma:g}')
    axes[1].plot(part['update'], part.f, label=f'γ={gamma:g}')
axes[0].set(xlabel='x', ylabel='y', title='Quỹ đạo trên f=0,1x²+2y²')
axes[1].set(xlabel='Số cập nhật', ylabel='f(x,y)', yscale='log', title='Cùng điểm đầu, η=0,28')
axes[0].legend(); axes[1].legend()
'''

PLOTS['Hinh_5_1_mlp_ablation'] = '''history = read_table('Bang_5_10_all_ablation_histories')
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, part in history.groupby('experiment', sort=False):
    axes[0].plot(part.epoch, part.loss, label=name)
    axes[1].plot(part.epoch, part.val_ap, label=name)
axes[0].set(xlabel='Epoch', ylabel='BCE có trọng số + L2', title='Loss của mọi cấu hình MLP')
axes[1].set(xlabel='Epoch', ylabel='AP validation', title='Giữ cả các lần thử chưa đạt')
axes[1].legend(fontsize=6)
'''

PLOTS['Hinh_5_2_learning_curves'] = '''history = read_table('Bang_5_5_learning_history')
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.epoch, history.loss, label='Train')
axes[0].plot(history.epoch, history.val_loss, label='Validation')
axes[0].set(xlabel='Epoch', ylabel='BCE có trọng số + L2', title='Learning curve MLP được chọn')
axes[0].legend()
axes[1].plot(history.epoch, history.val_ap)
axes[1].set(xlabel='Epoch', ylabel='AP validation', title='Chỉ số chọn checkpoint')
'''

PLOTS['Hinh_5_3_BP2_before_after'] = '''errors = read_table('Bang_5_6_BP2_error_before_after')
parameters = errors.parameter.unique()
fig, ax = plt.subplots(figsize=(9, 4))
for i, name in enumerate(errors.case.unique()):
    values = errors.loc[errors.case == name, 'relative_error'].to_numpy()
    ax.bar(np.arange(len(parameters))+(i-1)*.25, np.maximum(values,1e-16), width=.25, label=name)
ax.axhline(1e-6, color='red', linestyle='--', label='Giới hạn 10⁻⁶')
ax.set_xticks(np.arange(len(parameters)), parameters)
ax.set(yscale='log', ylabel='Sai số gradient tương đối', title='Lỗi BP2 được cố ý tạo và kết quả sửa')
ax.legend(fontsize=7)
'''

PLOTS['Hinh_5_4_vanishing_gradient'] = '''gradients = read_table('Bang_5_7_vanishing_gradient')
fig, ax = plt.subplots(figsize=(8, 4))
for name, part in gradients.groupby('case'):
    ax.plot(part.layer, np.maximum(part.gradient_norm,1e-16), 'o-', label=name)
ax.set(xlabel='Tầng (tầng ẩn đầu = 1)', ylabel='Chuẩn Frobenius của gradient W', yscale='log',
       title='Chẩn đoán gradient ở mạng sâu khi khởi tạo')
ax.legend()
'''

PLOTS['Hinh_5_5_network_architecture'] = '''from matplotlib.patches import Circle
sizes = plot_data['selected_mlp_sizes']
positions = [[(layer,float(y)) for y in (np.linspace(-1.3,1.3,min(size,5)) if size>1 else [0])]
             for layer,size in enumerate(sizes)]
fig, ax = plt.subplots(figsize=(10, 5))
for previous, following in zip(positions[:-1],positions[1:]):
    for x1,y1 in previous:
        for x2,y2 in following:
            ax.plot([x1,x2],[y1,y2],color='#c6d7e5',lw=.7,zorder=0)
for layer,(nodes,size) in enumerate(zip(positions,sizes)):
    for x,y in nodes:
        ax.add_patch(Circle((x,y),.11,facecolor='#2171b5' if layer<len(sizes)-1 else '#d95f0e',edgecolor='white'))
    ax.text(layer,1.75,f'{size} nơron',ha='center',fontweight='bold')
    if size>5:
        ax.text(layer,-1.65,'Vẽ một số nơron đại diện',ha='center',fontsize=8)
ax.set(xlim=(-.6,len(sizes)-.4),ylim=(-2,2.15)); ax.axis('off')
ax.set_title('MLP đã chọn: '+' – '.join(map(str,sizes)))
'''

PLOTS['Hinh_6_1_R3_reliability'] = '''from sklearn.calibration import calibration_curve
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([0,1],[0,1],'k--',label='Hiệu chỉnh lý tưởng')
for name in ['Weighted_BCE','Undersampling','Oversampling','Undersampling_corrected']:
    observed, predicted = calibration_curve(validation_scores.Class, validation_scores[name], n_bins=10, strategy='quantile')
    ax.plot(predicted,observed,'o-',markersize=3,label=name)
ax.set(xlabel='Xác suất dự đoán trung bình',ylabel='Tỷ lệ gian lận thực tế',title='Reliability trên validation')
ax.legend(fontsize=7)
'''

for name, table, column, label in [
    ('Hinh_6_2_labels_validation','Bang_6_3_R4_labels_validation','val_AP','AP validation'),
    ('Hinh_6_5_labels_test','Bang_6_8_test_label_budget','test_AP','AP test')]:
    PLOTS[name] = f'''# Trung bình và độ lệch chuẩn qua ít nhất 5 luồng ngẫu nhiên.
results = read_table({table!r})
summary = results.groupby('fraction')[{column!r}].agg(['mean','std']).reset_index()
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(summary.fraction*100,summary['mean'],yerr=summary['std'].fillna(0),marker='o',capsize=4)
ax.set_xticks([10,25,50,100])
ax.set(xlabel='Nhãn gian lận được dùng trong train (%)',ylabel={label!r},title='MLP khi thiếu nhãn gian lận')
'''

PLOTS['Hinh_6_3_cost_threshold'] = '''# Dựng lại đường chi phí từ điểm validation; không chọn ngưỡng bằng test.
fig, axes = plt.subplots(1,2,figsize=(12,4))
for ax,name in zip(axes,['Logistic','MLP']):
    for alert_cost in [2,5,10]:
        thresholds,costs = cost_curve(validation_scores.Class.to_numpy(),validation_scores[name].to_numpy(),
                                      validation_scores.Amount.to_numpy(),alert_cost)
        ax.plot(thresholds,costs,label=f'c={alert_cost}')
    ax.set(xlabel='Ngưỡng cảnh báo',ylabel='Tổng chi phí theo đơn vị dữ liệu',title=name+' — validation')
    ax.legend()
'''

for name, main_only in [('Hinh_6_4_PR_ROC',False),('Hinh_6_8_PR_ROC_main',True)]:
    selection = "['Logistic_original','Logistic','PLA','Pocket','MLP','PCA_T2','PCA_SPE']" if main_only else "[c for c in test_predictions.columns if c not in ['source_row','Class','Amount']]"
    PLOTS[name] = f'''# Tính lại PR/ROC từ điểm dự đoán đầy đủ, rồi vẽ bằng Matplotlib.
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score
names = {selection}
y_true = test_predictions.Class.to_numpy()
fig, axes = plt.subplots(1,2,figsize=(13,5))
for name in names:
    scores = test_predictions[name].to_numpy()
    precision,recall,_ = precision_recall_curve(y_true,scores)
    fpr,tpr,_ = roc_curve(y_true,scores)
    ap = average_precision_score(y_true,scores)
    axes[0].plot(recall,precision,label=f'{{name}}: AP={{ap:.3f}}')
    axes[1].plot(fpr,tpr,label=name)
axes[0].set(xlabel='Recall',ylabel='Precision',title='Đường Precision–Recall trên test')
axes[1].set(xlabel='False positive rate',ylabel='True positive rate',title='Đường ROC trên test')
axes[0].legend(fontsize=5 if len(names)>10 else 7)
axes[1].legend(fontsize=5 if len(names)>10 else 7)
'''

PLOTS['Hinh_6_6_test_reliability'] = '''from sklearn.calibration import calibration_curve
fig, ax = plt.subplots(figsize=(7,5))
ax.plot([0,1],[0,1],'k--',label='Hiệu chỉnh lý tưởng')
for name in ['R3_Weighted_BCE','R3_Undersampling','R3_Undersampling_corrected','R3_Oversampling']:
    observed,predicted = calibration_curve(test_predictions.Class,test_predictions[name],n_bins=10,strategy='quantile')
    ax.plot(predicted,observed,'o-',markersize=3,label=name)
ax.set(xlabel='Xác suất dự đoán trung bình',ylabel='Tỷ lệ gian lận thực tế',title='Reliability trên test')
ax.legend(fontsize=7)
'''

PLOTS['Hinh_6_7_confusion_matrix'] = '''# Ngưỡng MLP cho c=5 đã chọn trên validation và khóa trước test.
policies = read_table('Bang_6_7_test_cost_policies')
row = policies[(policies.model=='MLP') & (policies.c==5) & (policies.policy=='Cost_validation')].iloc[0]
predicted = test_predictions.MLP.to_numpy() >= row.threshold
y_true = test_predictions.Class.to_numpy()
matrix = np.array([[np.sum((y_true==0)&~predicted),np.sum((y_true==0)&predicted)],
                   [np.sum((y_true==1)&~predicted),np.sum((y_true==1)&predicted)]])
assert np.array_equal(matrix,np.array([[row.TN,row.FP],[row.FN,row.TP]]))
fig, axes = plt.subplots(1,2,figsize=(11,4))
for ax,values,title in [(axes[0],matrix,'Số lượng'),
                        (axes[1],matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1),'Tỷ lệ trong lớp thật')]:
    ax.imshow(values,cmap='Blues')
    for i in range(2):
        for j in range(2):
            text = f'{int(values[i,j]):,}' if ax is axes[0] else f'{values[i,j]:.3f}'
            ax.text(j,i,text,ha='center',va='center',color='white' if values[i,j]>.6*values.max() else 'black')
    ax.set_xticks([0,1],['Hợp lệ','Gian lận']); ax.set_yticks([0,1],['Hợp lệ','Gian lận'])
    ax.set(xlabel='Dự đoán',ylabel='Thực tế',title=title)
'''


def plot_cell(name):
    """Return visible plotting code, never an image loading/decompression call."""
    return PLOTS[name]+"\nfig.tight_layout()\nplt.show()\nplt.close(fig)\n"

"""Functions and classes of digital_twin/02 (pressure injuries digital twin: models), without the data.

They are copied without changes from the notebook `02_pressure_injuries_digital_twin_models`, so `03` (and the final .py
scripts) predict exactly like the model that was evaluated. The functions of 02 that read tables of the notebook
(fold_metrics, calib_data, test_data, test_row, test_auc, subgroup_labels, group_row, show_flags, show_importance,
show_shap) are not here: they need those tables as arguments first.
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from xgboost import XGBClassifier

# Constants of 02
SEED = 25   # same seed as the train / test split and the folds of digital_twin/01
N_FOLDS = 5
CLIP = 5   # limit of the scaled values: nothing beyond 5 standard deviations
MIN_DIFF = 0.005   # smallest difference of roc_auc that counts
N_HIDDEN = 16   # size of the memory: 16 numbers summarise the patient in every block
DROPOUT = 0.3   # share of the units switched off at random while training (30 %), against overfitting
BATCH_SIZE = 32        # admissions (or ulcers) in each training step
LEARNING_RATE = 0.003  # size of each correction of the weights
WEIGHT_DECAY = 0.0001  # small penalty on big weights, against overfitting
MAX_EPOCHS = 100       # never more than 100 passes over the fit admissions
PATIENCE = 10          # we stop after 10 epochs without improving in inner
MIN_ROC_AUC = 0.6    # below: the model barely separates the events
MIN_LIFT = 1.5       # below: it finds the events almost as random
MAX_STD = 0.05       # above: the roc_auc depends too much on the fold


def tasks_of(target):
    """Give the tasks of one target: y_end has two (end_dies, end_long), the rest only one, with the same name as the target."""
    if target == 'y_end':
        return ['end_dies', 'end_long']   # class 0 = dies, class 2 = alive, 30 days or more
    return [target]                       # yes / no target: one task


def get_masks(table, k):
    """Give the three parts of fold k as True / False per block: fit (the model learns), inner (stop and tune) and val (we measure)."""
    mask_val = table['fold'].eq(k)                                # the patients of fold k: we measure the model here
    mask_inner = table[f'inner_{k}']                              # patients chosen in digital_twin/01 for fold k: early stopping and tuning
    mask_fit = table['fold'].ne(-1) & ~mask_val & ~mask_inner     # We keep the rest of the train patients: not test (fold -1), not val and not inner
    return mask_fit, mask_inner, mask_val


def true_labels(table, task):
    """Give the real answer of one task in every block: 1 (it happens), 0 (it does not happen) or empty (not known)."""
    if task == 'end_dies':
        return table['y_end'].eq(0).astype(float)   # 1 if the class is 0 (dies), else 0
    if task == 'end_long':
        return table['y_end'].eq(2).astype(float)   # 1 if the class is 2 (alive, 30 days or more), else 0
    return table[task].astype(float)                # the other targets are already 1 / 0


def make_preprocess():
    """Give a new recipe, not learned yet: fill the gaps with the median, then scale every column (mean 0, standard deviation 1)."""
    # keep_empty_features: a column that is all empty in fit stays (filled with 0) instead of being dropped, so the columns never change
    imputer = SimpleImputer(strategy = 'median', keep_empty_features = True)
    return make_pipeline(imputer, StandardScaler())


def prepare_fold(table, k, columns):
    """Give the inputs of all the train blocks of fold k, without gaps and scaled, with the recipe learned only in fit."""
    mask_fit, mask_inner, mask_val = get_masks(table, k)
    mask_train = mask_fit | mask_inner | mask_val   # all the train blocks, no test (| means "or")

    # We learn the median, the mean and the standard deviation only with the fit blocks (so val does not leak into the model)
    preprocess = make_preprocess().fit(table.loc[mask_fit, columns])
    # We apply them to all the train blocks and we cut the extreme values at -5 and +5
    values = np.clip(preprocess.transform(table.loc[mask_train, columns]), -CLIP, CLIP)
    return pd.DataFrame(values, columns = columns, index = table.index[mask_train], dtype = 'float32') 


def show_metrics(folds):
    """Show the mean and the standard deviation of the 5 folds metrics for every task."""
    display(folds.groupby('task', sort = False)[['rate', 'roc_auc', 'pr_auc', 'pr_auc_lift', 'brier', 'brier_skill']].agg(['mean', 'std']).round(3))


def compare_folds(folds_a, folds_b):
    """Compare two models fold by fold (folds_a, folds_b: outputs of fold_metrics; positive = model b is better)."""
    paired = folds_a.merge(folds_b, on = ['task', 'fold'], suffixes = ('_a', '_b'), validate = 'one_to_one')
    paired['diff_roc_auc'] = paired['roc_auc_b'] - paired['roc_auc_a']   # > 0 = b ranks better
    paired['diff_pr_auc'] = paired['pr_auc_b'] - paired['pr_auc_a']      # > 0 = b finds the events better
    paired['diff_brier'] = paired['brier_a'] - paired['brier_b']         # a minus b, because a lower brier is better: > 0 = b is better
    paired['b_wins'] = paired['diff_roc_auc'] > 0                        # True in the folds where b has more roc_auc
    # We summarise the 5 folds of every task in one row
    return paired.groupby('task', sort = False).agg(
        roc_auc_a = ('roc_auc_a', 'mean'),         # mean roc_auc of a
        roc_auc_b = ('roc_auc_b', 'mean'),         # mean roc_auc of b
        diff_roc_auc = ('diff_roc_auc', 'mean'),   # mean gain of roc_auc
        diff_pr_auc = ('diff_pr_auc', 'mean'),     # mean gain of pr_auc
        diff_brier = ('diff_brier', 'mean'),       # mean gain of brier
        folds_b_wins = ('b_wins', 'sum'))          # in how many of the 5 folds b wins (True counts as 1)


def verdict(comparison):
    """Say if model b helps, hurts or makes no clear change in every task (rule decided before looking: at least 0.005 of roc_auc and 4 of the 5 folds)."""
    helps = comparison['diff_roc_auc'].ge(MIN_DIFF) & comparison['folds_b_wins'].ge(4)    # b gains at least 0.005 and wins in 4 or 5 folds
    hurts = comparison['diff_roc_auc'].le(-MIN_DIFF) & comparison['folds_b_wins'].le(1)   # b loses at least 0.005 and wins in 0 or 1 folds
    # We write 'helps' where helps is True, 'hurts' where hurts is True and 'no clear change' in the rest
    return pd.Series(np.select([helps, hurts], ['helps', 'hurts'], default = 'no clear change'), index = comparison.index)


def make_model(name, settings = None):
    """Give a new model of one kind: 'logreg', 'rf' or 'xgb' (settings: a small dict with the settings to change, e.g. {'alpha': 1.0})."""
    if name == 'logreg':
        model = LogisticRegression(
            alpha = 10,            # strong penalty, so it does not overfit (higher alpha = more penalty)
            max_iter = 1000,       # enough steps to converge
            random_state = SEED,   # same result every time
        )
    elif name == 'rf':
        model = RandomForestClassifier(
            n_estimators = 200,       # number of trees
            min_samples_leaf = 50,    # no leaves with very few blocks, against overfitting
            max_features = 'sqrt',    # columns tried in each split: the square root of the number of columns
            max_samples = 0.3,        # share of the blocks in each tree (30 %), to make it fast
            n_jobs = -1,              # all the processors
            random_state = SEED,      # same result every time
        )
    elif name == 'xgb':
        model = XGBClassifier(
            n_estimators = 300,        # number of trees, each one corrects the errors of the ones before
            max_depth = 3,             # shallow trees, against overfitting
            learning_rate = 0.05,      # small steps: every tree corrects only a little
            subsample = 0.8,           # share of the blocks in each tree (80 %)
            colsample_bytree = 0.5,    # share of the columns in each tree (50 %)
            min_child_weight = 50,     # no leaves with very few blocks, against overfitting
            tree_method = 'hist',      # fast method: it groups the values in bins
            n_jobs = -1,               # all the processors
            random_state = SEED,       # same result every time
        )
    # We change only the settings we ask for: ** turns {'alpha': 1.0} into alpha = 1.0
    if settings:
        model.set_params(**settings)
    return model


def cv_table_model(model_name, table, columns, target, settings = None):
    """Give the out-of-fold predictions of one target with a table model, which sees one block at a time (model_name: 'logreg', 'rf' or 'xgb'; columns: its inputs)."""
    # We start with an empty table of predictions: one row per block, one column per task (end_dies, end_long or the target)
    oof = pd.DataFrame(np.nan, index = table.index, columns = tasks_of(target))
    for k in range(N_FOLDS):
        mask_fit, _, mask_val = get_masks(table, k)    # the _ is inner: table models do not use it
        X = prepare_fold(table, k, columns)            # our function: inputs the median on gaps and scales the variables, with the recipe learned in fit
        val_idx = table.index[mask_val]                # rows of the validation blocks

        # We train with the fit blocks that have an answer, each one with its weight
        y_fit = table.loc[mask_fit, target].dropna().astype(int)
        model = make_model(model_name, settings)
        model.fit(X.loc[y_fit.index], y_fit, sample_weight = table.loc[y_fit.index, 'weight'])

        # We predict the validation blocks: one probability per class (y_end has 3, the rest 2: no / yes)
        p_hat = model.predict_proba(X.loc[val_idx])
        if target == 'y_end':
            oof.loc[val_idx, 'end_dies'] = p_hat[:, 0]   # class 0 = dies
            oof.loc[val_idx, 'end_long'] = p_hat[:, 2]   # class 2 = alive, 30 days or more
        else:
            oof.loc[val_idx, target] = p_hat[:, 1]       # class 1 = yes

    # Check that every validation block has a prediction, and test has none
    assert oof.loc[table['fold'].ge(0)].notna().all().all()
    assert oof.loc[table['fold'].eq(-1)].isna().all().all()
    return oof


def make_sequences(table, key, target, X, mask):
    """Give one sequence per admission (or ulcer) of the mask, with its blocks in order (key: hadm_id or ulcer_id; X: the prepared inputs)."""
    sequences = []
    # We go admission by admission (or ulcer by ulcer); the table is already in order of block
    for _, stay in table.loc[mask].groupby(key):   # the _ is the hadm_id (or ulcer_id): we do not need it
        sequences.append({
            'index': stay.index.to_numpy(),                                         # rows of the admission (or ulcer), to put the predictions back
            'X': torch.tensor(X.loc[stay.index].to_numpy(), dtype = torch.float32), # inputs: [[row of block 0: X_0], [X_1], ...,[X_n]]
            'y': torch.tensor(stay[target].to_numpy(dtype = 'float32')),            # real answer of every block (empty = not known)
            'w': torch.tensor(stay['weight'].to_numpy(dtype = 'float32')),          # weight of every block
        })
    return sequences


def collate(batch):
    """Join several sequences in one batch: the short ones are filled with padding until they are as long as the longest."""
    # We put the same part of every sequence in its own list
    index, lengths, X, y, w = [], [], [], [], []
    for stay in batch:
        index.append(stay['index'])
        lengths.append(len(stay['X']))
        X.append(stay['X'])
        y.append(stay['y'])
        w.append(stay['w'])

    return {
        'index': index,                                                                  # rows of the table of every sequence
        'lengths': torch.tensor(lengths),                                                # real blocks of every sequence, without padding
        'X': pad_sequence(X, batch_first = True, padding_value = 0.0),                   # padding inputs = 0
        'y': pad_sequence(y, batch_first = True, padding_value = float('nan')),          # padding answers = empty, so they never count
        'w': pad_sequence(w, batch_first = True, padding_value = 0.0),                   # padding weight = 0
    }


class TwinNet(nn.Module):
    """The network of the twin: a summary of every block, a GRU that carries the memory, and the output."""

    def __init__(self, n_inputs, n_outputs):
        super().__init__()   # we start nn.Module, the base of every PyTorch network
        # Layer 1, summary of every block: inputs -> 16 numbers (Linear), negatives to 0 (ReLU), 30 % switched off (Dropout)
        self.summary = nn.Sequential(nn.Linear(n_inputs, N_HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        # Layer 2, memory: reads the summaries in order and mixes every block with what it remembers of the blocks before
        self.memory = nn.GRU(N_HIDDEN, N_HIDDEN, batch_first = True)   # batch_first: X is (admissions, blocks, inputs)
        # Layer 3, output: 16 numbers -> one score per class (3 for y_end, 1 for a yes / no target)
        self.out = nn.Linear(N_HIDDEN, n_outputs)

    def forward(self, X):
        """Give the scores of every block. X: (admissions, blocks, inputs) -> (admissions, blocks, outputs)."""
        state = self.summary(X)          # summary of every block: (admissions, blocks, 16)
        state, _ = self.memory(state)    # state of the twin in every block, with its past: (admissions, blocks, 16); _ is the last state, we do not need it
        return self.out(state)           # scores of every block: (admissions, blocks, outputs)


def n_outputs(target):
    """Give the number of outputs of the network: 3 for y_end (dies / alive < 30 d / alive >= 30 d), 1 for a yes / no target."""
    if target == 'y_end':
        return 3
    return 1


def gru_loss(scores, y, w, target):
    """Give the error of a batch: the weighted mean of the error of the blocks with a real answer (scores, y, w: (admissions, blocks))."""
    known = ~y.isnan()   # True in the blocks with a real answer, False in the padding and where the answer is not known
    if known.sum() == 0:
        # nothing to learn in this batch: we give 0, but built from scores, so backward() still works
        return scores.sum() * 0

    # We compute the error of every known block (reduction = 'none': one error per block, not the mean yet)
    if target == 'y_end':
        # 3 classes: softmax turns the 3 scores into probabilities, and the error is -log(probability of the real class)
        errors = nn.functional.cross_entropy(scores[known], y[known].long(), reduction = 'none')
    else:
        # yes / no: sigmoid turns the score into a probability p, and the error is -[y log(p) + (1 - y) log(1 - p)]
        # scores[..., 0]: the only output column, so scores go from (admissions, blocks, 1) to (admissions, blocks)
        errors = nn.functional.binary_cross_entropy_with_logits(scores[..., 0][known], y[known], reduction = 'none')

    # We give every block its weight: sum(error_i * w_i) / sum(w_i)
    return (errors * w[known]).sum() / w[known].sum()


def train_epoch(net, loader, optimizer, target):
    """Train the network one epoch (all the fit admissions once, in batches of 32) and give the mean error of the batches."""
    net.train()   # train mode: dropout on
    losses = []
    for batch in loader:                                                     # the loader gives the batches in a new random order every epoch
        optimizer.zero_grad()                                                # we forget the corrections of the batch before
        loss = gru_loss(net(batch['X']), batch['y'], batch['w'], target)     # error of this batch
        loss.backward()                                                      # how every weight must change to lower the error (gradient)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)                      # if the correction is huge, we shrink it to size 1 (stable training)
        optimizer.step()                                                     # we change the weights a small step
        losses.append(loss.item())                                           # item: the error as a normal Python number
    return np.mean(losses)


def eval_loss(net, batch, target):
    """Give the error of the network in one batch without training (we use it with all the inner admissions at once)."""
    net.eval()   # eval mode: dropout off
    with torch.no_grad():
        return gru_loss(net(batch['X']), batch['y'], batch['w'], target).item()


def train_net(target, seq_fit, seq_inner):
    """Train one network for one target with early stopping in inner, and give the network of the best epoch, the error per epoch and the best epoch."""
    torch.manual_seed(SEED)                                   # same starting weights and same order of batches every time
    n_inputs = seq_fit[0]['X'].shape[1]                       # columns of X: the number of inputs of the target
    net = TwinNet(n_inputs, n_outputs(target))
    # Adam: the method that changes the weights, with steps of 0.003 and the penalty on big weights
    optimizer = torch.optim.Adam(net.parameters(), lr = LEARNING_RATE, weight_decay = WEIGHT_DECAY)
    # DataLoader: takes the fit admissions in random groups of 32 and joins every group with collate
    loader = DataLoader(seq_fit, batch_size = BATCH_SIZE, shuffle = True, collate_fn = collate)
    inner_batch = collate(seq_inner)                          # all the inner admissions in one batch

    best_loss = np.inf   # the best inner error so far (infinite at start, so the first epoch is always better)
    best_epoch = 0
    rows = []            # one row per epoch: its fit and inner error
    for epoch in range(1, MAX_EPOCHS + 1):
        loss_fit = train_epoch(net, loader, optimizer, target)    # the network learns with fit
        loss_inner = eval_loss(net, inner_batch, target)          # we measure it in inner, without learning
        rows.append({'epoch': epoch, 'fit': loss_fit, 'inner': loss_inner})

        # We keep a copy of the weights when the inner error is the best so far
        if loss_inner < best_loss:
            best_loss = loss_inner
            best_epoch = epoch
            best_weights = copy.deepcopy(net.state_dict())   # deepcopy: a real copy; without it, it would keep changing with the training

        # We stop when inner has not improved in the last 10 epochs
        if epoch - best_epoch >= PATIENCE:
            break

    net.load_state_dict(best_weights)   # we go back to the weights of the best epoch
    return net, pd.DataFrame(rows), best_epoch


def predict_net(net, sequences, target):
    """Give the probabilities of a trained network for every real block of the sequences, one row per block (index: rows of the admission or ulcer)."""
    net.eval()   # eval mode: dropout off
    with torch.no_grad():
        scores = net(collate(sequences)['X'])            # all the sequences in one batch, with padding: (admissions, blocks, outputs)

    # We turn the scores into probabilities
    if target == 'y_end':
        p_hat = torch.softmax(scores, dim = -1).numpy()  # 3 probabilities per block that sum 1: [dies, alive < 30 d, alive >= 30 d]
    else:
        p_hat = torch.sigmoid(scores[..., 0]).numpy()    # probability of yes per block: (admissions, blocks)

    # We take out the padding: one small table per admission (or ulcer), only with its real blocks
    tables = []
    for i, stay in enumerate(sequences):                 # i: position of the admission in the batch
        n = len(stay['X'])                               # real blocks of this admission
        if target == 'y_end':
            tables.append(pd.DataFrame({'end_dies': p_hat[i, :n, 0], 'end_long': p_hat[i, :n, 2]}, index = stay['index']))
        else:
            tables.append(pd.DataFrame({target: p_hat[i, :n]}, index = stay['index']))
    return (
        pd.concat(tables)              # all the admissions one under the other
        .astype('float64')             # same number format as the oof of the table models
    )


def cv_gru(table, key, columns, target):
    """Give the out-of-fold predictions of one target with the GRU, with the same folds as the table models, and the best epoch of every fold."""
    oof = pd.DataFrame(np.nan, index = table.index, columns = tasks_of(target))   # predictions, empty at start
    best_epochs = []
    for k in range(N_FOLDS):
        start = time.time()
        mask_fit, mask_inner, mask_val = get_masks(table, k)
        X = prepare_fold(table, k, columns)                                 # inputs of the train blocks, recipe learned in fit
        # One sequence per admission (or ulcer) in every part of the fold
        seq_fit = make_sequences(table, key, target, X, mask_fit)           # it learns here
        seq_inner = make_sequences(table, key, target, X, mask_inner)       # early stopping
        seq_val = make_sequences(table, key, target, X, mask_val)           # we predict here

        net, history, best_epoch = train_net(target, seq_fit, seq_inner)
        predictions = predict_net(net, seq_val, target)
        oof.loc[predictions.index, predictions.columns] = predictions       # every prediction to its row of the admission (or ulcer) table
        best_epochs.append(best_epoch)
        print(f'{target}, fold {k}: best epoch {best_epoch} of {len(history)}, {time.time() - start:.0f} s')
    return oof, best_epochs


def screen_tasks(folds, folds_clinical):
    """Mark every task of a model as keep, warning or drop, with the reasons."""
    folds = folds.copy()
    folds['pr_auc_lift'] = folds['pr_auc'] / folds['rate']                              # how many times better than random at finding events
    folds['brier_skill'] = 1 - folds['brier'] / (folds['rate'] * (1 - folds['rate']))   # 0 = as good as saying always the prevalence
    screen = folds.groupby('task', sort = False).agg(
        roc_auc = ('roc_auc', 'mean'),
        roc_auc_std = ('roc_auc', 'std'),
        pr_auc_lift = ('pr_auc_lift', 'mean'),
        brier_skill = ('brier_skill', 'mean'),
    )
    # We compare the model with the clinical score (helps = the model is better)
    screen['beats_clinical'] = verdict(compare_folds(folds_clinical, folds)).eq('helps')

    # Drop: worse than the prevalence, or it barely separates the events
    drops = pd.DataFrame({
        'brier_skill <= 0': screen['brier_skill'].le(0),
        f'roc_auc < {MIN_ROC_AUC}': screen['roc_auc'].lt(MIN_ROC_AUC),
    })
    # Warning: we keep the task but report it as a limitation
    warnings = pd.DataFrame({
        f'lift < {MIN_LIFT}': screen['pr_auc_lift'].lt(MIN_LIFT),
        f'roc_auc std > {MAX_STD}': screen['roc_auc_std'].gt(MAX_STD),
        'does not beat clinical': ~screen['beats_clinical'],
    })

    # The decision: drop wins over warning, warning over keep
    screen['decision'] = 'keep'
    screen.loc[warnings.any(axis = 1), 'decision'] = 'warning'
    screen.loc[drops.any(axis = 1), 'decision'] = 'drop'

    # The reasons: the names of all the rules that the task breaks
    reasons = drops.join(warnings)
    screen['reasons'] = reasons.apply(lambda row: ', '.join(row.index[row]), axis = 1)   # e.g. 'brier_skill <= 0, lift < 1.5'
    return screen


def to_logit(p):
    """Turn probabilities into logits, as one column."""
    p = np.clip(np.asarray(p, dtype = float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def corrected_p(data):
    """Out-of-fold corrected prediction: the line of each fold is fitted on the other 4."""
    p_new = pd.Series(index = data.index, dtype = float)
    for k in range(N_FOLDS):
        others = data.loc[data['fold'].ne(k)]
        this = data.loc[data['fold'].eq(k)]
        line = LogisticRegression(alpha = 1e-6).fit(to_logit(others['p']), others['y'], sample_weight = others['w'])
        p_new[this.index] = line.predict_proba(to_logit(this['p']))[:, 1]
    return p_new


def curve_points(p, y, w):
    """Weighted mean prediction and real rate of 10 groups, from low to high prediction."""
    data = pd.DataFrame({'p': p, 'y': y, 'w': w})
    data['bin'] = pd.qcut(data['p'], 10, duplicates = 'drop')
    data['wp'] = data['w'] * data['p']
    data['wy'] = data['w'] * data['y']
    sums = data.groupby('bin', observed = True)[['wp', 'wy', 'w']].sum()
    return pd.DataFrame({'p': sums['wp'] / sums['w'], 'y': sums['wy'] / sums['w']})


def prepare_final(table, part):
    """Give the inputs of any table of blocks without gaps and scaled, with the recipe learned in all the train patients."""
    values = np.clip(part['preprocess'].transform(table[part['columns']]), -part['clip'], part['clip'])
    return pd.DataFrame(values, index = table.index, columns = part['columns'], dtype = 'float32')


def predict_twin(part, table):
    """Give the calibrated predictions of one target for any table of blocks, one row per block."""
    X = prepare_final(table, part)
    if part['kind'] == 'gru':
        # one sequence per admission (or ulcer) with all its blocks, and the network predicts every block
        all_blocks = pd.Series(True, index = table.index)
        sequences = make_sequences(table, part['key'], part['target'], X, all_blocks)
        p = predict_net(part['model'], sequences, part['target']).loc[table.index]
    else:   # LR
        proba = part['model'].predict_proba(X)
        p = pd.DataFrame({part['target']: proba[:, 1]}, index = table.index)   # class 1 = yes

    for task in p.columns:   # the correction, where it helped
        if part['calibrators'][task] is not None:
            p[task] = part['calibrators'][task].predict_proba(to_logit(p[task]))[:, 1]

    # after the correction, dies and alive >= 30 d could sum more than 1: then we divide both by their sum
    if part['target'] == 'y_end':
        total = p['end_dies'] + p['end_long']
        too_big = total > 1
        p.loc[too_big, 'end_dies'] = p.loc[too_big, 'end_dies'] / total[too_big]
        p.loc[too_big, 'end_long'] = p.loc[too_big, 'end_long'] / total[too_big]
    return p


def train_final_net(target, sequences, n_epochs):
    """Train one network for one target with all the train sequences, a fixed number of epochs (no early stopping)."""
    torch.manual_seed(SEED)                                   # same starting weights and same order of batches every time
    net = TwinNet(sequences[0]['X'].shape[1], n_outputs(target))
    optimizer = torch.optim.Adam(net.parameters(), lr = LEARNING_RATE, weight_decay = WEIGHT_DECAY)
    loader = DataLoader(sequences, batch_size = BATCH_SIZE, shuffle = True, collate_fn = collate)
    for epoch in range(n_epochs):
        train_epoch(net, loader, optimizer, target)
    return net


def three_metrics(y, p, w):
    return [roc_auc_score(y, p, sample_weight = w),
            average_precision_score(y, p, sample_weight = w),
            brier_score_loss(y, p, sample_weight = w)]

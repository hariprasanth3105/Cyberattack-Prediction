# Network Intrusion Detection using Machine Learning

A cybersecurity case study that builds machine learning classifiers to detect network intrusions — flagging malicious traffic as it occurs and identifying the specific type of attack — using the classic KDD-style network connection dataset.

## Business Context

As organizations grow more digitally dependent, network security has become critical to protecting data, revenue, and reputation. Every device on a network is a potential entry point for attackers using techniques like Denial-of-Service (DoS), buffer overflows, port scanning, password guessing, and rootkits.

Traditional signature-based Intrusion Detection Systems (IDS) struggle to keep up with the pace and diversity of new attack behaviour. This project explores a machine-learning-based approach to intrusion detection: using historical network connection data to train models that can automatically flag anomalous or malicious traffic, and classify the type of attack when one is detected.

## Objective

The dataset contains network connection records captured across 10 different attack categories plus normal traffic, provided as **separate imbalanced files per attack type**. The task involves two classification problems:

1. **Binary classification** — Is the connection `Normal` or an `Attack`?
2. **Multi-class classification** — Which specific type of activity is it: `Normal`, `Back`, `Buffer Overflow`, `FTP Write`, `Guess Password`, `Neptune`, `NMap`, `Port Sweep`, `Root Kit`, `Satan`, or `Smurf`?

## Dataset

Each network connection record is described by 41 features grouped into four categories:

| Category | Examples |
|---|---|
| **Basic connection features** | duration, protocol_type, service, flag, src_bytes, dst_bytes, land, wrong_fragment, urgent |
| **Content-based features** | hot, num_failed_logins, logged_in, num_compromised, root_shell, su_attempted, num_file_creations, num_shells |
| **Time-based traffic features** | count, srv_count, serror_rate, rerror_rate, same_srv_rate, diff_srv_rate |
| **Host-based traffic features** | dst_host_count, dst_host_srv_count, dst_host_same_srv_rate, dst_host_serror_rate, dst_host_rerror_rate |

Data was provided as 10 separate CSVs (one per attack type + one normal traffic file), which were merged into a single dataset and tagged with an `attack_type` label.

**Merged dataset:** 817,551 rows × 42 columns

**Class distribution (highly imbalanced):**

| Attack Type | Count | % of Data |
|---|---|---|
| Normal | 576,710 | 70.54% |
| Neptune | 227,228 | 27.79% |
| Satan | 5,019 | 0.61% |
| Smurf | 3,007 | 0.37% |
| PortSweep | 2,964 | 0.36% |
| NMap | 1,554 | 0.19% |
| Back | 968 | 0.12% |
| GuessPassword | 53 | 0.006% |
| BufferOverflow | 30 | 0.004% |
| RootKit | 10 | 0.001% |
| FTPWrite | 8 | 0.001% |

## Approach

### 1. Data Preparation
- Loaded and concatenated all 10 per-attack CSV files, labelling each with its `attack_type`.
- Standardized column names and verified no missing values remained post-merge.
- Derived a binary target `is_attack` (0 = Normal, 1 = Attack) for the binary classification task.
- Used the original `attack_type` column as the multi-class target.

### 2. Train-Test Split
- 80/20 stratified split (`stratify=y_binary`) to preserve class ratios across train and test sets, given the severe class imbalance.
- Train: 654,040 rows | Test: 163,511 rows
- The same split indices were reused for the multi-class target to keep binary and multi-class experiments on identical train/test rows.

### 3. Feature Scaling
- Applied `StandardScaler` to continuous numeric features only, excluding nominal (`protocol_type`, `service`, `flag`) and binary/flag columns (`land`, `logged_in`, `root_shell`, `su_attempted`, `is_host_login`, `is_guest_login`).

### 4. Binary Classification — Normal vs. Attack
- Trained an **XGBoost Classifier** with `scale_pos_weight` set to the class imbalance ratio (~2.39) instead of oversampling, and `eval_metric='logloss'`.
- Recall was prioritized as the key metric, since missing an actual attack (false negative) is far more costly than a false alarm in an intrusion detection context.
- Validated stability using 5-fold cross-validation (scoring on recall).

**Results (Test Set):**

| Metric | Normal (0) | Attack (1) |
|---|---|---|
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1-score | 1.00 | 1.00 |

- Only 9 misclassifications out of 163,511 test samples (5 Normal→Attack, 4 Attack→Normal).
- 5-fold cross-validated recall consistently above **0.9997** across all folds, confirming the model is stable and not overfitting to a single split.

### 5. Multi-Class Classification — Attack Type
- Encoded the 11-class target using `LabelEncoder`.
- Trained an **XGBoost Classifier** (`objective='multi:softprob'`, `eval_metric='mlogloss'`) to predict the specific attack category.
- Majority classes (Normal, Neptune, Satan, Smurf, PortSweep, NMap, Back) achieved near-perfect precision, recall, and F1 (1.00).
- Extremely rare classes (fewer than 30–100 samples each) were harder to classify reliably — e.g. RootKit recall was 0.00 on its 2 test samples, while BufferOverflow, FTPWrite, and GuessPassword performed well despite their small size.

### 6. Handling Extreme Rarity: Class Grouping (instead of SMOTE)
- **SMOTE was deliberately avoided** for the rarest classes (BufferOverflow, FTPWrite, GuessPassword, RootKit — each with under 60 samples). Oversampling such tiny classes to match the majority would require generating a very large volume of synthetic data, which risks the model learning patterns that don't reflect real traffic and hurting generalization.
- Instead, the four rarest classes were **grouped into a single `Rare_Attack` category**, reducing the problem from 11 classes to 8 and giving the model a more learnable minority class (101 combined samples).
- Applied `compute_sample_weight(class_weight='balanced')` to further counteract residual imbalance during training.
- This regrouping improved recall on rare attack types compared to treating each ultra-rare class independently.

## Model Evaluation Metrics

- **Confusion matrix** and **classification report** (precision, recall, F1-score) for both binary and multi-class models.
- **Recall** was the primary metric of interest for the binary model, since false negatives (missed attacks) carry higher risk than false positives in an IDS context.
- **5-fold cross-validation** (recall-scoring) used to confirm model stability beyond a single train/test split.

## Tech Stack

- **Language:** Python
- **Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn (train_test_split, StandardScaler, LabelEncoder, cross_val_score, compute_sample_weight, metrics), XGBoost

## Repository Structure

```
├── Cyberattack_CS2.ipynb                                  # Full analysis: data merge, EDA, binary & multi-class modelling
└── README.md
```

## Key Learnings

- Class imbalance in security data can be extreme (some attack types make up <0.01% of traffic); `scale_pos_weight` and `compute_sample_weight` can handle this without inflating the dataset with synthetic samples.
- SMOTE isn't always the right tool — for classes with only a handful of real samples, grouping rare categories together can be a more reliable strategy than synthetic oversampling.
- Recall is the more business-relevant metric over pure accuracy in intrusion detection, since undetected attacks are far costlier than false alarms.
- Near-perfect scores on majority classes can mask poor performance on rare-but-critical attack types — per-class metrics matter more than aggregate accuracy in imbalanced security datasets.

---

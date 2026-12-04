import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
base = os.path.join(os.path.dirname(__file__), "..")
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["Normal"], fontSize=9.4, leading=12.2, spaceAfter=5)
H = ParagraphStyle("H", parent=ss["Heading2"], fontSize=11.5, spaceBefore=6, spaceAfter=3)
T = ParagraphStyle("T", parent=ss["Title"], fontSize=15, spaceAfter=4)
def P(t, s=B): return Paragraph(t, s)
def tbl(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([("FONTSIZE", (0,0), (-1,-1), 8.3), ("GRID", (0,0), (-1,-1), .4, colors.grey),
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e8eef5")), ("ALIGN", (2,0), (-1,-1), "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 2), ("BOTTOMPADDING", (0,0), (-1,-1), 2)]))
    return t
S = []
S.append(P("Rebuilding the NSL-KDD intrusion detector: what the numbers say once the evaluation is fixed", T))
S.append(P("<b>Summary.</b> The original project reported accuracy that did not measure generalization. After rebuilding it on the "
 "official train/test split with leakage-free preprocessing and five attack categories, the SVM and ANN reach about "
 "<b>75&ndash;77% test accuracy and 0.52&ndash;0.60 macro-F1</b>. Class weights and oversampling clearly help the rare classes "
 "(U2R, R2L), but they trade precision for recall, and neither can detect attack types absent from the training data."))
S.append(P("1. What was wrong with the original", H))
S.append(P("The ANN&rsquo;s reported accuracy was computed with <font face='Courier'>model.evaluate(X_train, y_train)</font>, i.e. on the data "
 "it was trained on. If the 98.46% figure was that value, it is a training-set number; I could not confirm this because I did not see "
 "the original run&rsquo;s output. The code also split only <font face='Courier'>KDDTrain+</font> at random (the official test file was never used), "
 "fit chi2 feature selection on the <i>test</i> set with test labels, trained the SVM on the unselected features anyway, dropped the "
 "categorical columns, and framed the task as binary normal/anomaly, which hides weak per-category performance. "
 "The size of the train/test gap is visible in the rebuilt pipeline: training accuracy is 95&ndash;99.5% while test accuracy is 75&ndash;77%."))
S.append(P("2. Method", H))
S.append(P("Official <font face='Courier'>KDDTrain+</font> (125,973 rows) for training and <font face='Courier'>KDDTest+</font> (22,544 rows) for evaluation only. "
 "Protocol, service and flag are one-hot encoded; numeric columns are min-max scaled; 30 features are chosen with chi2. All three steps are fit on "
 "the training file only. Labels are mapped to normal, DoS, Probe, R2L and U2R. Two models (RBF SVM; MLP with 64-32 hidden units, 60 epochs) are "
 "each trained under three strategies: <b>none</b>, <b>class weights</b> (balanced), and <b>random oversampling</b> of each minority class to 10,000 training rows. "
 "ANN results are means over three seeds; the SVM is deterministic. Nothing was tuned on the test set. "
 "The test set is harder by design: 17 attack types appear only in it, and classes are very uneven "
 "(train: 67,343 normal, 45,927 DoS, 11,656 Probe, 995 R2L, 52 U2R; test U2R has 67 rows)."))
S.append(P("3. Results", H))
rows = [["Model","Strategy","Train acc","Test acc","Test macro-F1","R2L recall","U2R recall","U2R prec."],
 ["SVM","none","0.985","0.748","0.516","0.106","0.015","0.500"],
 ["SVM","class weights","0.951","0.765","0.600","0.259","0.463","0.144"],
 ["SVM","oversample","0.979","0.760","0.604","0.218","0.448","0.224"],
 ["ANN","none","0.995","0.766","0.542 \u00b1 0.010","0.179","0.045","0.519"],
 ["ANN","class weights","0.982","0.771","0.591 \u00b1 0.016","0.227","0.433","0.245"],
 ["ANN","oversample","0.993","0.772","0.583 \u00b1 0.017","0.185","0.229","0.228"]]
S.append(tbl(rows, [.55*inch,.95*inch,.7*inch,.7*inch,1.05*inch,.8*inch,.8*inch,.75*inch]))
S.append(Spacer(1,4))
S.append(P("<b>Overall accuracy barely changes</b> (74.8&ndash;77.2%) because normal and DoS dominate the test set; macro-F1 is the metric that moves. "
 "Per-class precision, recall and F1 for all configurations are in <font face='Courier'>results/summary.md</font>."))
S.append(Image(os.path.join(base,"results","recall_by_class.png"), width=6.3*inch, height=2.14*inch))
S.append(P("4. What changes for the rare classes", H))
S.append(P("<b>Without any handling,</b> U2R is essentially undetected (1 of 67 rows for the SVM, about 4.5% for the ANN) and R2L recall is 11&ndash;18%. "
 "The SVM&rsquo;s R2L precision is 0.99 and its U2R precision 0.50, which only says that the few alerts it raises are usually right while it misses almost everything."))
S.append(P("<b>With class weights or oversampling,</b> macro-F1 rises 4&ndash;9 points; U2R recall rises to roughly 20&ndash;46% and R2L recall by about 1&ndash;15 points. "
 "DoS and normal are nearly unchanged. The cost is precision: U2R precision drops to 0.14&ndash;0.25, so most U2R alerts are false alarms "
 "(for the class-weighted SVM, about 31 true hits among roughly 215 U2R predictions). Whether that is acceptable depends on the cost of a missed "
 "privilege-escalation attack versus analyst time."))
S.append(P("<b>The two fixes are not distinguishable</b> here: 0.600 vs 0.604 for the SVM, and 0.591 vs 0.583 for the ANN with seed standard deviations of about 0.016. "
 "Class weights are simpler, since they add no training rows; oversampling grew the SVM training set from 126k to about 145k rows."))
S.append(P("<b>Novel attacks are the real ceiling.</b> 686 of 2,885 R2L test rows (24%) belong to attack types never seen in training; recall on them is about 0 in every "
 "configuration. On R2L attacks that were seen in training, recall is 14&ndash;34% depending on strategy. Rebalancing reweights what the model already knows; it cannot supply "
 "signatures for new attack types."))
S.append(P("5. Caveats", H))
S.append(P("The SVM is a single run, and the ANN shows up to 0.03 swings in test accuracy across seeds, so differences below about 0.02 macro-F1 should not be "
 "over-read. The MLP is capped at 60 epochs and does not fully converge; hyperparameters (including 30 selected features) were fixed in advance, not tuned. "
 "U2R has only 67 test rows (recall moves in ~1.5-point steps). Random oversampling duplicates rows (U2R &times;192) rather than creating new ones, so SMOTE or a "
 "cost-sensitive loss is worth trying. The Keras network was replaced by scikit-learn&rsquo;s MLP because TensorFlow was unavailable in the build environment. "
 "These test numbers also should not be compared with published figures that use random splits of the training file."))
SimpleDocTemplate(os.path.join(base,"NOTE.pdf"), pagesize=letter, leftMargin=.75*inch, rightMargin=.75*inch,
                  topMargin=.6*inch, bottomMargin=.6*inch, title="NSL-KDD IDS rebuild: findings").build(S)

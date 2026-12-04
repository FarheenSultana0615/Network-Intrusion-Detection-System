"""Network Intrusion Detection GUI (NSL-KDD, 5 attack categories).

Workflow: Load train file -> Load test file -> Preprocess -> pick imbalance strategy ->
Run SVM / ANN -> per-class report. Preprocessing, feature selection and models are fit on the
training file only; the test file is used once, for evaluation.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import tkinter
from tkinter import *
from tkinter.filedialog import askopenfilename
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from pipeline import load_nsl_kdd, train_model, predict, CLASSES

main = tkinter.Tk()
main.title(" NETWORK INTRUSION DETECTION SYSTEM USING MACHINE LEARNING ")
main.geometry("1300x700")

state = {"train_path": None, "test_path": None, "Xtr": None, "ytr": None,
         "Xte": None, "yte": None, "results": {}, "fitted": None}
strategy_var = StringVar(value="none")


def show(msg, clear=False):
    if clear:
        text.delete("1.0", END)
    text.insert(END, msg)
    main.update_idletasks()


def load_train():
    p = askopenfilename(initialdir="data", title="Select KDDTrain+.txt")
    if p:
        state["train_path"] = p
        pathlabel.config(text="train: " + os.path.basename(p) + "   test: " +
                         os.path.basename(state["test_path"] or "-"))
        show("Training file selected.\n", clear=True)


def load_test():
    p = askopenfilename(initialdir="data", title="Select KDDTest+.txt")
    if p:
        state["test_path"] = p
        pathlabel.config(text="train: " + os.path.basename(state["train_path"] or "-") +
                         "   test: " + os.path.basename(p))
        show("Test file selected.\n", clear=True)


def preprocess():
    if not (state["train_path"] and state["test_path"]):
        show("Select both the official train and test files first.\n", clear=True)
        return
    state["Xtr"], state["ytr"] = load_nsl_kdd(state["train_path"])
    state["Xte"], state["yte"] = load_nsl_kdd(state["test_path"])
    show("Labels mapped to normal / DoS / Probe / R2L / U2R.\n"
         "Encoding, scaling and feature selection are fit on the training file only (at model time).\n\n",
         clear=True)
    show("Class counts (train | test):\n")
    for c in CLASSES:
        show(f"  {c:7s} {(state['ytr'] == c).sum():7d} | {(state['yte'] == c).sum():6d}\n")


def run(model_name):
    if state["Xtr"] is None:
        show("Run 'Preprocess Dataset' first.\n", clear=True)
        return
    strat = strategy_var.get()
    show(f"Training {model_name} with imbalance strategy '{strat}' ... (can take a few minutes)\n", clear=True)
    pre, model = train_model(model_name, strat, state["Xtr"], state["ytr"])
    pred = predict(pre, model, state["Xte"])
    yte = state["yte"]
    macro = f1_score(yte, pred, labels=CLASSES, average="macro", zero_division=0)
    state["results"][(model_name, strat)] = macro
    state["fitted"] = (pre, model)
    show(f"{model_name} / {strat}\nTest accuracy: {accuracy_score(yte, pred):.4f}   Macro-F1: {macro:.4f}\n\n")
    show(classification_report(yte, pred, labels=CLASSES, zero_division=0, digits=3) + "\n")
    show("Confusion matrix (rows = true, cols = predicted; order " + ", ".join(CLASSES) + ")\n")
    show(str(confusion_matrix(yte, pred, labels=CLASSES)) + "\n")


def detect():
    if state["fitted"] is None:
        show("Train a model first.\n", clear=True)
        return
    p = askopenfilename(initialdir="data", title="Select a file in NSL-KDD format")
    if not p:
        return
    X, _ = load_nsl_kdd(p)
    pre, model = state["fitted"]
    pred = predict(pre, model, X)
    show(f"{os.path.basename(p)}: predicted category counts\n", clear=True)
    for c, n in zip(*np.unique(pred, return_counts=True)):
        show(f"  {c:7s} {n}\n")


def graph():
    if not state["results"]:
        show("Run at least one model first.\n", clear=True)
        return
    names = [f"{m}\n{s}" for (m, s) in state["results"]]
    plt.bar(range(len(names)), list(state["results"].values()))
    plt.xticks(range(len(names)), names)
    plt.ylabel("Macro-F1 on KDDTest+")
    plt.show()


font = ("times", 16, "bold")
title = Label(main, text=" NETWORK INTRUSION DETECTION SYSTEM USING MACHINE LEARNING ")
title.config(bg="PaleGreen2", fg="Khaki4", font=font, height=3, width=120)
title.place(x=0, y=5)

font1 = ("times", 14, "bold")
for label, cmd, y in [("Select KDDTrain+ file", load_train, 100), ("Select KDDTest+ file", load_test, 140),
                      ("Preprocess Dataset", preprocess, 180)]:
    Button(main, text=label, command=cmd, font=font1).place(x=700, y=y)

Label(main, text="Imbalance strategy:", font=font1, bg="PeachPuff2").place(x=700, y=235)
OptionMenu(main, strategy_var, "none", "class_weight", "oversample").place(x=900, y=232)

for label, cmd, y in [("Run SVM", lambda: run("SVM"), 285), ("Run ANN", lambda: run("ANN"), 325),
                      ("Detect on another file", detect, 365), ("Macro-F1 comparison", graph, 405)]:
    Button(main, text=label, command=cmd, font=font1).place(x=700, y=y)

pathlabel = Label(main, bg="DarkOrange1", fg="white", font=("times", 11, "bold"))
pathlabel.place(x=700, y=470)

text = Text(main, height=30, width=80, font=("courier", 10))
text.place(x=10, y=100)
main.config(bg="PeachPuff2")
main.mainloop()

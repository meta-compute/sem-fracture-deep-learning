"""Recompute the manuscript comparisons from saved labels, using only Python."""
import csv
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CLASSES = ("Brittle", "Ductile", "Mixed")
VIT = "tinyvit_21m_"
MIL = VIT + "dual_attention_mil/"
RES = VIT + "global_local_residual_mil/r1b_class_weighted/"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def manifests():
    rows = read(DATA / "dataset_split.csv")
    aug = read(DATA / "dataset_split_augmented.csv")
    labels = {(r["filename"], r["label"]) for r in read(DATA / "Labels.csv")}
    groups = {}
    parts = {}
    for row in rows:
        f, y, g, split = (row[k] for k in ("filename", "label", "group", "split"))
        check((f, y) in labels and g == f.rsplit("_", 1)[0], f)
        check(groups.setdefault(g, split) == split, g)
        parts.setdefault(split, {})[f] = y
    check(len(rows) == len({r["filename"] for r in rows}) == 1961, "unique images")
    for s, counts, n in [("train", (589,711,102),147), ("validation",(117,142,21),28),
                         ("test",(116,143,20),31)]:
        check(Counter(parts[s].values()) == dict(zip(CLASSES, counts)), s)
        check(list(groups.values()).count(s) == n, s + " groups")
    extra = [r for r in aug if r["filename"].startswith("augmented/")]
    check(len(extra) == 609 and len({r["filename"] for r in aug}) == 2570, "views")
    check([r for r in aug if r not in extra] == rows, "manifest change")
    for r in extra:
        parent = r["filename"].split("_",1)[1].rsplit("_aug_",1)[0]
        check(r["label"] == parts["train"].get(parent+".png") == "Mixed"
              and r["split"] == "train" and r["group"] == parent.rsplit("_",1)[0], parent)
    if "--images" in sys.argv:
        for r in aug:
            p = DATA / r["label"] / r["filename"]
            with p.open("rb") as img:
                check(img.read(8) == b"\x89PNG\r\n\x1a\n", str(p))
    return parts


def scores(truth, pred):
    matrix = [[sum(truth[k] == a and pred[k] == b for k in truth)
               for b in CLASSES] for a in CLASSES]
    columns = list(zip(*matrix))
    f1 = [2*row[i]/(sum(row)+sum(columns[i])) for i,row in enumerate(matrix)]
    correct = sum(row[i] for i,row in enumerate(matrix))
    return [correct, correct/len(truth), sum(f1)/3, *f1,
            matrix[2][2]/max(1,sum(columns[2])), matrix[2][2]/sum(matrix[2]),
            matrix[2][2]], matrix


def main():
    parts = manifests()
    predictions = {}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("file split column correct accuracy macro_f1 brittle_f1 ductile_f1 mixed_f1 mixed_precision mixed_recall mixed_tp".split())

    def evaluate(path, split, column="predicted", epoch=None):
        rows = read(RESULTS / path)
        if epoch:
            rows = [r for r in rows if int(r["epoch"]) == epoch]
        truth = parts[split]
        pred = {r["filename"]: r[column] for r in rows}
        check(len(rows) == len(pred) and pred.keys() == truth.keys(), path)
        for r in rows:
            f = r["filename"]
            check(r["actual"] == truth[f] and pred[f] in CLASSES, (path,f))
            if "group" in r:
                check(r["group"] == f.rsplit("_",1)[0], (path,f))
        metrics, matrix = scores(truth, pred)
        writer.writerow([path,split,column]+[f"{x:.4f}" if isinstance(x,float) else x for x in metrics])
        predictions[path] = pred
        return pred

    evaluate("resnet50/validation_predictions.csv","validation")
    evaluate("resnet50_finetune/validation_predictions.csv","validation","finetuned_prediction")
    evaluate("resnet50_finetune/test_predictions.csv","test")
    for path in sorted((RESULTS / "shared_pipeline").rglob("*_predictions.csv")):
        evaluate(str(path.relative_to(RESULTS)), path.name.split("_")[0])
    for split in ("validation","test"):
        baseline = evaluate(VIT+"quantile_pooling/"+split+"/prediction_audit.csv",split,"original")
        evaluate(VIT+"quantile_pooling/"+split+"/prediction_audit.csv",split,"quantile")
        evaluate(VIT+"group_exemplar/"+split+"/prediction_audit.csv",split,"exemplar")
        evaluate(MIL+split+"_prediction_audit.csv",split,"mil")
        evaluate(MIL+"threshold_experiment_050_038/"+split+"_predictions.csv",split,"modified_prediction")
    evaluate(RES+"validation_prediction_trace.csv","validation","r1b",19)
    evaluate(RES+"test_evaluation/test_prediction_audit.csv","test","r1b_prediction")
    original = evaluate(VIT+"finetune/test_prediction_audit.csv","test")
    check(original == baseline, "baseline disagreement")
    augmented = predictions["shared_pipeline/augm/tinyvit_21m_finetune/test_predictions.csv"]
    truth = parts["test"]
    changes = []
    for f,y in sorted(truth.items()):
        if (original[f] == y) != (augmented[f] == y):
            changes.append([y,f,original[f],augmented[f],"Corrected" if augmented[f] == y else "New error"])
    expected = read(ROOT / "supplementary/table_s3.csv")
    check(sorted(changes) == sorted(list(r.values()) for r in expected), "Table S3")
    for steel, target in {"100Cr6":(52,3,4,4,5,7),"304":(44,0,0,9,9,9),
                          "316L":(44,4,1,1,2,2),"X65":(51,3,2,0,1,2),
                          "mX65":(88,1,3,0,0,0)}.items():
        keys = [f for f in truth if f.startswith(steel+"_")]
        mixed = [f for f in keys if truth[f]=="Mixed"]
        observed = (len(keys), *(sum(p[f]!=truth[f] for f in keys) for p in (original,augmented)),
                    *(sum(p[f]=="Mixed" for f in mixed) for p in (original,augmented)),len(mixed))
        check(observed == target, (steel,observed))
    print("Split, group, augmentation, Table 6 and Table S3 checks passed.", file=sys.stderr)


if __name__ == "__main__":
    main()

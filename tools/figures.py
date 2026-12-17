"""Regenerate the comparison panels and export validation histories."""
import csv
import json
from xml.sax.saxutils import escape
from verify import ROOT, RESULTS, VIT, CLASSES, manifests, read, scores

FIG = ROOT / "figures"


def label(x, y, text, size=16, color="#17324a", anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" '
            f'font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(text))}</text>')


def svg(name, height, elements):
    (FIG / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}">\n'
        '<rect width="100%" height="100%" fill="white"/>\n' +
        "\n".join(elements) + "\n</svg>\n", encoding="utf-8")


def matrices():
    truth = manifests()["test"]
    panels = [
        ("Whole image", VIT+"finetune/test_prediction_audit.csv", "predicted"),
        ("Mixed augmentation", "shared_pipeline/augm/tinyvit_21m_finetune/test_predictions.csv", "predicted"),
        ("Quantile correction", VIT+"quantile_pooling/test/prediction_audit.csv", "quantile")]
    for index, file in [(1,"mixed.svg"), (2,"quantile.svg")]:
        elements = []
        for offset, (title, path, key) in zip((0,480), (panels[0],panels[index])):
            pred = {r["filename"]:r[key] for r in read(RESULTS/path)}
            metrics, matrix = scores(truth,pred)
            elements.append(label(offset+260,32,title,21))
            for i,row in enumerate(matrix):
                y = 86+i*75
                elements.append(label(offset+92,y+42,CLASSES[i],15,anchor="end"))
                elements.append(label(offset+161+i*117,72,CLASSES[i]))
                for j,count in enumerate(row):
                    x = offset+104+j*117
                    pct = count/sum(row)
                    rgb = ",".join(str(round(a+(b-a)*pct)) for a,b in zip((238,245,247),(13,78,99)))
                    ink = "white" if pct > .55 else "#163047"
                    elements.extend([f'<rect x="{x}" y="{y}" width="115" height="73" fill="rgb({rgb})"/>',
                                     label(x+57,y+32,count,21,ink),label(x+57,y+56,f"{pct:.1%}",14,ink)])
            elements.append(label(offset+270,344,f"Macro-F1  {metrics[2]:.4f}     Mixed F1  {metrics[5]:.4f}"))
        svg(file,366,elements)


def histories():
    models = ["resnet18","resnet50","deit_tiny","tinyvit_11m","tinyvit_21m"]
    names = ["ResNet-18","ResNet-50","DeiT-Tiny","TinyViT-11M","TinyViT-21M"]
    elements = [label(22,32,"Validation macro-F1",20,anchor="start"),
                label(934,32,"Head only  →  selective fine-tuning",16,anchor="end")]
    with (ROOT / "supplementary/validation.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["encoder","epoch","validation_macro_f1"])
        for i,model in enumerate(models):
            folder = RESULTS / (model+"_finetune")
            if model == "resnet50":
                head = json.loads((RESULTS / model / "validation_metrics.json").read_text())
                history = json.loads((folder / "finetuning_history.json").read_text())
            else:
                d = json.loads((folder / "experiment_summary.json").read_text())
                head = d.get("head_only",d.get("baseline"))
                history = next((d[k] for k in ("history","training_history","finetuning_history")
                                if k in d),None) or d["finetuning"]["history"]
            values = [head["macro_f1"],*history["val_macro_f1"]]
            writer.writerows((model,j,v) for j,v in enumerate(values))
            y = 85+i*48
            a,b = values[0],max(values)
            x,z = [round(205+4900*(v-.87)) for v in (a,b)]
            elements.extend([label(22,y+6,names[i],17,anchor="start"),
                             f'<path d="M{x} {y} H{z}" stroke="#82a9ab" stroke-width="4"/>',
                             f'<circle cx="{x}" cy="{y}" r="6" fill="white" stroke="#275778" stroke-width="3"/>',
                             f'<circle cx="{z}" cy="{y}" r="7" fill="#006d65"/>',
                             label(930,y+6,f"{a:.4f}  →  {b:.4f}",16,anchor="end")])
    for i in range(7):
        elements.append(label(205+i*98,325,f"{.87+i*.02:.2f}",14))
    svg("validation.svg",347,elements)


if __name__ == "__main__":
    histories()
    matrices()

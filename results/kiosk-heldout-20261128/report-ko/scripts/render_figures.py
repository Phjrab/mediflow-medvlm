"""Build presentation PNGs from the aggregated CSVs using Matplotlib + Noto Sans CJK."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if FONT.is_file():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#263843", "text.color": "#263843",
                     "xtick.color": "#405564", "ytick.color": "#405564"})
BLUE, GREEN, ORANGE, GRAY = "#2055a1", "#08796d", "#b6581b", "#718491"


def data(name, parent=False):
    path = (ROOT.parent if parent else ROOT / "data") / name
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(ROOT / "figures" / name, dpi=140, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def training():
    train = data("training_loss.csv", parent=True)
    val = data("validation-loss.csv")
    x = [int(row["step"]) for row in train]
    y = [float(row["loss"]) for row in train]
    xv = [int(row["step"]) for row in val]
    yv = [float(row["loss"]) for row in val]
    med = [median(y[max(0, i-19):i+1]) for i in range(len(y))]
    fig, (left, right) = plt.subplots(1,2,figsize=(13,5.1),layout="constrained")
    left.plot(x, y, color=BLUE, alpha=.30, lw=.8, label="step별 손실")
    left.plot(x, med, color=BLUE, lw=2, label="직전 20 step 중앙값")
    left.set(title="훈련 손실",ylabel="답변 토큰 손실 (로그 척도)",yscale="log")
    left.legend(loc="lower left",frameon=False, fontsize=10)
    right.plot(xv,yv,"o-",color=GREEN,lw=2,ms=5)
    right.set(title="자동 라벨 검증 손실 · 고정 32장",yscale="log")
    right.annotate("3.67967",(0,yv[0]),xytext=(13,-5),textcoords="offset points",color=GREEN)
    right.annotate("0.03274",(xv[-1],yv[-1]),xytext=(-7,13),ha="right",textcoords="offset points",color=GREEN)
    for ax in (left,right):
        ax.set_xlabel("Optimizer step")
        ax.set_xlim(-25,815)
        ax.set_xticks([0,100,200,300,400,500,600,700,783])
        ax.grid(axis="y",alpha=.22)
    fig.suptitle("기존 VQA 어댑터에서 시작한 사진 추가 학습",fontsize=19,fontweight="bold")
    save(fig,"training-validation-loss.png")


def lineage():
    rows=data("label-lineage.csv")
    fig,ax=plt.subplots(figsize=(11,5.4),layout="constrained")
    y=list(range(len(rows)))
    fields=[("frozen_train","동결 학습",BLUE),("frozen_validation","동결 검증",GREEN),
            ("threshold_excluded","임계값 미달",ORANGE),("review_required_test","테스트 보류","#a5b9c5")]
    start=[0]*len(rows)
    for key,label,color in fields:
        vals=[int(r[key]) for r in rows]
        ax.barh(y,vals,left=start,height=.56,label=label,color=color)
        start=[a+b for a,b in zip(start,vals)]
    vals=[int(r["scope_excluded"])+int(r["duplicate_label_excluded"]) for r in rows]
    ax.barh(y,vals,left=start,height=.56,label="범위·중복 제외",color="#c3c6d3")
    for i,r in enumerate(rows):
        ax.text(int(r["inventory"])+140,i,f"{int(r['inventory']):,}장",va="center",fontsize=11)
    ax.set_yticks(y,[r["name_ko"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0,14000)
    ax.set_xlabel("인벤토리에 기록된 사진 수")
    ax.set_title("영역별 자동 라벨 채택과 보류",loc="left",fontsize=19,fontweight="bold",pad=30)
    ax.grid(axis="x",alpha=.20)
    ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncols=5,fontsize=10)
    save(fig,"label-lineage.png")


def results():
    rows=[r for r in data("holdout-performance.csv") if r["vlm_ref_accuracy"]]
    fig,ax=plt.subplots(figsize=(10,5.4),layout="constrained")
    n=list(range(len(rows)))
    w=.31
    dp=[("vlm_ref","최종 VLM",BLUE,-w/2),("teacher_ref","기존 분류기",GRAY,w/2)]
    for field,name,color,delta in dp:
        heights=[100*float(r[field+"_accuracy"]) for r in rows]
        bars=ax.bar([i+delta for i in n],heights,width=w,label=name,color=color)
        labels=[f"{a:.1f}%\n{r[field+'_correct']}/{r['tested']}" for a,r in zip(heights,rows)]
        ax.bar_label(bars,labels=labels,fontsize=10,padding=4)
    ax.set_ylim(0,116)
    ax.set_yticks([0,20,40,60,80,100])
    ax.set_xticks(n,[r["name_ko"] for r in rows])
    ax.set_ylabel("데이터셋 기준 라벨 일치율 (%)")
    ax.set_title("같은 홀드아웃 사진에서의 비교",loc="left",fontsize=19,fontweight="bold",pad=30)
    ax.legend(loc="upper left",frameon=False,ncols=2)
    ax.grid(axis="y",alpha=.23)
    fig.supxlabel("안구 32장은 기준 라벨 없이 두 모델 출력 일치 18/32로 별도 보고",fontsize=10)
    save(fig,"holdout-comparison.png")


def confusion():
    table=[r for r in data("scalp-confusion.csv") if r["reference"]!="양호"]
    names=[r["reference"] for r in table]+["양호"]
    z=[[int(r[c]) for c in names] for r in table]
    fig,ax=plt.subplots(figsize=(10,6.0),layout="constrained")
    image=ax.imshow(z,cmap="Blues",vmin=0,vmax=30)
    for i,row in enumerate(z):
        for j,num in enumerate(row):
            ax.text(j,i,num,color="white" if num>=17 else "#283c50",ha="center",va="center",
                    fontsize=13,fontweight="bold" if i==j else "regular")
    ax.set_xticks(range(len(names)),names)
    ax.set_yticks(range(len(table)),[r["reference"] for r in table])
    ax.set_xlabel("VLM 예측 클래스")
    ax.set_ylabel("기준 라벨")
    ax.set_title("두피 홀드아웃 혼동행렬 · 클래스마다 30장",fontsize=18,fontweight="bold")
    fig.colorbar(image,ax=ax,shrink=.8,label="사진 수")
    save(fig,"scalp-confusion.png")


if __name__=="__main__":
    training()
    lineage()
    results()
    confusion()

"""Render the H1 research report from the stored, checked results (NumPy, Matplotlib)."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path):
    return json.loads(path.read_bytes())


def table(columns, rows):
    head="".join(f"<th>{s}</th>" for s in columns)
    body="".join("<tr>"+"".join(f"<td>{s}</td>" for s in row)+"</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def bracket(s, denom="bks"):
    return f"{s[denom+'_min_pct']['mean']:.1f}–{s[denom+'_max_pct']['mean']:.1f}%"


def chart(a,b):
    for name in ("Microsoft YaHei","SimHei","Noto Sans CJK SC"):
        if any(f.name==name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"]=name
            break
    plt.rcParams["axes.unicode_minus"]=False
    fig,ax=plt.subplots(figsize=(8.8,4.5))
    colors=["#126568","#A34B16"]
    for k,(stats,title) in enumerate(((a,"贪心"),(b,"512 选优"))):
        for i,(p,cell) in enumerate(stats.items()):
            s=cell["all"]
            x=int(p)+((-1.1 if not k else 1.1) if p in b else 0)
            lo,hi=[s[f"bks_{end}_pct"]["mean"] for end in ("min","max")]
            ax.vlines(x,lo,hi,colors=colors[k],linewidth=4,label=title if not i else None)
            ax.hlines([lo,hi],x-.7,x+.7,colors=colors[k],linewidth=2)
    px=[int(p) for p in a if p!="20"]
    ax.plot(px,[a[str(p)]["all"]["recover64_pct"]["mean"] for p in px],color="#575B78",
            marker="o",linewidth=1.4,label="贪心前缀后 64 次采样的实得改善")
    ax.axhline(50,color="#222",lw=1,ls="--")
    ax.text(72.3,51.3,"50%",ha="right",fontsize=9)
    ax.set(xlim=(14,74),ylim=(0,100),xticks=[20,40,50,60,70],
           xlabel="冻结前缀占全部工序的比例（%）",ylabel="可挽回的原始 Gap（%）")
    ax.grid(axis="y",color="#ddd",alpha=.65)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper right",frameon=False,fontsize=9)
    ax.set_title("40 个实例的固定前缀反事实",loc="left",fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE/"prefix_gap.png",dpi=175)
    plt.close(fig)


def main():
    a,b=[load(HERE/f) for f in ("summary.json","summary_k512.json")]
    agg=load(ROOT/"h1_bounds/results/summary.json")["groups"]["all"]["metrics"]
    selected=load(ROOT/"h1_bounds/k512/results/summary.json")["groups"]["all"]["metrics"]
    intervention=load(ROOT/"h1_probe/results/same_machine_summary.json")["both"]
    s=intervention["metrics"]
    chart(a,b)
    rows=[]
    for p in a:
        g=a[p]["all"]
        counts=g["bks_counts"]
        rows.append([p+"%",bracket(g),bracket(g,"true"),bracket(b[p]["all"]) if p in b else "—",
                     f"{counts['above_half']} / {counts['at_most_half']} / {counts['unresolved']}"])
    intervals=table(["冻结前缀","贪心 · 官方参考","贪心 · 真实最优","512 选优 · 官方参考",
                     "贪心实例数 · 可过半 / 至多一半 / 待定"],rows)
    cells=[]
    for key in ("TA_30x20","TA_50x20","DMU_30x20","DMU_50x20"):
        cells.append([key.replace("_"," ").replace("x","×"),bracket(a["40"][key]),bracket(a["50"][key]),
                      bracket(b["40"][key]),bracket(b["50"][key])])
    contrast=table(["每组 10 例","贪心 · 40%","贪心 · 50%","512 选优 · 40%","512 选优 · 50%"],cells)
    stages=[]
    for title,metrics in (("贪心",agg),("512 选优",selected)):
        for lb,method in (("basic","工件和机器负荷"),("strong","含释放时间与后续工序")):
            def display(k):
                return f"{metrics[lb+'_'+k+'_pct']['mean']:.1f}%"
            second=metrics[lb+"_second_half_pct"]
            stages.append([title,method,*[display(k) for k in ("early","middle","end")],
                           f"{second['mean']:.1f}% [{second['ci95'][0]:.1f}, {second['ci95'][1]:.1f}]"])
    segments=table(["轨迹","下界","0–40%","40–70%","70–100%","50–100% [95% 区间]"],stages)
    samples=[]
    for p in ("40","50","60","70"):
        r=a[p]["all"]
        samples.append([p+"%",f"{r['spread_pct']['mean']:.2f}%",f"{r['median_spread']:.2f}%",
                        r["spread_above_5"],r["spread_above_10"],r["improved"],
                        f"{r['recover64_pct']['mean']:.2f}%"])
    tails=table(["切点","平均极差","中位极差","极差 >5%","极差 >10%","优于贪心","挽回原 Gap"],samples)
    readrows=lambda file:list(csv.DictReader(file.open(encoding="utf-8-sig")))
    cases=readrows(HERE/"per_instance.csv")
    cases512=readrows(HERE/"per_instance_k512.csv")
    counts_exact=lambda x:sum(int(r["combined_lb"])==int(r["combined_ub"]) for r in x)
    refs=readrows(HERE/"reference_match.csv")
    ref_improvements=sum(int(r["public_bks"])<int(r["official_ref"]) for r in refs)
    ref_opt=sum(int(r["public_bks"])==int(r["global_lb"]) for r in refs)
    def gap(records):
        return mean(100*(int(r["greedy"])/int(r["official_ref"])-1) for r in records if r["percent"]=="40")
    def upperci(cell):
        ci=cell["bks_max_pct"]["bootstrap95"]
        return f"{ci[0]:.1f}%–{ci[1]:.1f}%"
    impact=s["high_minus_low_absolute_pct"]
    prop_audit=load(ROOT/"h1_probe/propagation/oracle_test.json")
    load_test=load(ROOT/"h1_bounds/results/load_congestion.json")
    load_effect={k: load_test[k]["summary"]["groups"]["all"]["metrics"]
                 ["second_half_critical_difference_pp"]["mean"] for k in ("greedy","k512")}
    p60=a["60"]["all"]
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BOPO 的调度误差在何时形成？H1 验证报告</title>
<style>body{{max-width:1000px;margin:42px auto;padding:0 24px;font:16px/1.76 "Microsoft YaHei",system-ui,sans-serif;color:#202c34}}
h1,h2{{line-height:1.4}}h1{{font-size:32px}}h2{{font-size:23px;margin-top:38px}}table{{border-collapse:collapse;font-size:14px;width:100%;margin:12px 0;display:block;overflow:auto}}
th,td{{padding:7px 13px;text-align:right;border-bottom:1px solid #d6dfe2;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef4f3}}a{{color:#126568}}figure{{margin:24px 0}}img{{max-width:100%;height:auto}}figcaption,small{{font-size:14px;color:#46545e}}code,pre{{font-size:13px}}pre{{overflow:auto;background:#f4f6f6;padding:14px}}@media print{{body{{margin:0}}h2{{break-after:avoid}}table,figure{{break-inside:avoid}}}}</style>
<h1>BOPO 的调度误差在何时形成？</h1>
<p>2026 年 12 月 2 日 · H1 验证 · Taillard 与 DMU，各取全部 30×20、50×20 实例，共 40 例。</p>
<p><b>在这 40 例的贪心调度上，H1 的“大部分 Gap 源自中后段”不成立。</b>冻结前 40% 的原始动作后，即使允许余下 60% 工序采用任意合法排法，平均最多可挽回原始 Gap 的 {a['40']['all']['bks_max_pct']['mean']:.1f}%。冻结一半后，上限降到 {a['50']['all']['bks_max_pct']['mean']:.1f}%。从 512 个候选中选出的轨迹，对应区间分别为 {bracket(b['40']['all'])} 和 {bracket(b['50']['all'])}。个别实例仍有很大的残局改善空间。</p>
<h2>1　固定开局后，尾段还可以挽回多少？</h2>
<p>沿用官方 BOPO 检查点和追加式排程语义。每个动作选择一个工件的下一道工序，排在该工件与机器都可用的最早时间。冻结动作前缀同时固定其机器顺序和工件、机器就绪时间。对每个实例，记原轨迹工期为 C，参考工期为 B，前缀后所有合法尾段中的最短工期为 V。表内份额为 (C−V)/(C−B)，先逐例计算，再对实例等权平均。</p>
{intervals}
<p>每个区间的左端来自已找到且逐工序重放过的可行尾段，右端来自固定前缀后任何排程都必须满足的工期下界。200 个贪心残差中有 {counts_exact(cases)} 个、80 个 512 选优残差中有 {counts_exact(cases512)} 个已把条件最优工期夹到同一个整数。“真实最优”列同时计入全局最优工期的不确定性。“—”表示该切点仅对贪心做了条件求解。</p>
<figure><img src="prefix_gap.png" alt="不同前缀长度下的平均可恢复 Gap 及 64 次采样实际改善"><figcaption>竖线是固定 40 例的求解上下界。圆点为保留原贪心尾段作为退路时，仅用 BOPO 重新采样 64 次实际挽回的份额。</figcaption></figure>
{contrast}
<p>也可直接看整个基准平均 Gap 的下降比例，此时各例对结果的权重与原始相对 Gap 成正比。用此口径，40% 切点的贪心区间为 {a['40']['all']['pooled_min_pct']:.1f}–{a['40']['all']['pooled_max_pct']:.1f}%，512 选优区间为 {b['40']['all']['pooled_min_pct']:.1f}–{b['40']['all']['pooled_max_pct']:.1f}%。</p>
<p>以上是指定 40 例的有限基准结果。如果将每组视为类似实例的样本，按“数据集 × 尺寸”分层、以实例为单位重采样 10,000 次，贪心 40% 切点的<b>平均上界</b>的 95% 区间为 {upperci(a['40']['all'])}，50% 切点为 {upperci(a['50']['all'])}。它度量实例构成变化带来的不确定性，与表内的求解区间含义不同。</p>
<h2>2　文档中的两项 Gate 1 诊断</h2>
{segments}
<p>分母是从空排程到完整排程的全轨迹下界增长。基础下界取工件就绪加剩余工件工作量、机器就绪加剩余机器工作量的最大值。增强下界额外叠加机器上任务子集的最早释放、总时长与最短后续工件链。两种下界均在终点等于实际工期。下界何时增长取决于何时能证明约束已收紧，固定前缀实验另行衡量可恢复 Gap。</p>
{tails}
<p>每例每个切点都保留同一贪心前缀与解码器 LSTM 状态，另取 64 条独立随机尾段，共 10,240 条。极差定义为 (最差−最好)/最好。60% 切点的平均极差为 {p60['spread_pct']['mean']:.2f}%，但选择最好的尾段并与原贪心择优，平均只挽回原 Gap 的 {p60['recover64_pct']['mean']:.2f}%。两类读数对应不同分母。</p>
<h2>3　高拥挤状态的单步改动</h2>
<p>拥挤度取两个不同候选工件此刻要求同一台机器的比例。每个实例和 10% 进度桶内，后半程高拥挤四分位的原决策落在最终任一关键路径的概率比其余决策高 {agg['second_half_critical_difference_pp']['mean']:.2f} 个百分点。关键路径由最终机器顺序的零松弛工序确定，属于事后标记。</p>
<p>改用文档所述的排队负荷，取各机候选工序加工量的最大值除以全部剩余加工量，后半程高拥挤工序更常落在关键路径上，贪心与 512 选优的概率差分别为 +{load_effect['greedy']:.2f} 和 +{load_effect['k512']:.2f} 个百分点。比较高拥挤与其余决策的每步下界增长，两种解码、两种下界所得倍率的 95% 区间均包含 1。<a href="../h1_bounds/results/load_congestion.json">排队负荷诊断结果</a></p>
<p>在中段和终局各匹配一对高、低拥挤决策，均处于同一实例、同一进度小桶且可选工件数相同。要求另一个工件在原动作开始时就能争用同一机器，强制切换到其中 BOPO 概率最高者，再恢复贪心。40 例共 {intervention['matched_pairs']} 对、160 次替换。工期绝对变化的均值为高拥挤 {s['high_absolute_pct']['mean']:.3f}%、低拥挤 {s['low_absolute_pct']['mean']:.3f}%，配对差 {impact['mean']:+.3f} 个百分点，95% 实例分层区间 [{impact['ci95'][0]:+.3f}, {impact['ci95'][1]:+.3f}]。这个对照未检出高拥挤决策的替换影响更大。其他拥挤定义或多步联合改动仍需另测。</p>
<h2>4　解码、证书和适用范围</h2>
<p>40 例的官方参考平均 Gap 为贪心 {gap(cases):.2f}%、512 选优 {gap(cases512):.2f}%。每个实例的 512 个候选包含 1 条贪心和 511 条独立全轨迹采样，选择最小工期。后一分析回顾已选中的轨迹。所有贪心调度的整型工期和机器顺序均与官方 K=1 入口对齐。单实例使用一个模型检查点、一个采样种子流。这里比较的是冻结开局后可达到的工期，早期决策与后续的交互会计入冻结前缀造成的限制。</p>
<p>固定前缀的 CP-SAT 模型使用整数工序区间、工件先后、机器互斥和前缀就绪约束。单线程 CP-SAT 9.14.6206 每个残差限 0.9 确定性时间单位。可行解还来自官方参考机器序在剩余工序上的投影和关键块局部搜索。参考机器序仅用于离线求解证书。下界合并 CP-SAT、解析负荷与释放时间、候选工期传播及全局公开下界。传播检验在指定截止工期下推断必需的机器先后顺序，若前置链或机器工作量超出可用时间窗，则排除该工期。相同轨迹上较晚切点的可行解也适用于较早切点，较早的下界适用于较晚切点。CP 条件模型在 210 个可穷举小状态上与真最优值一致，独立传播检验在 {prop_audit['prefixes']:,} 个可穷举前缀上均给出合法下界。</p>
<p>官方实例随附的参考工期用于与 BOPO 对齐。已将所有工件的机器和时长逐项匹配到 ScheduleOpt 的固定快照，其中 {ref_improvements} 例有更好的公开上界，{ref_opt} 例的公开上下界相等。设全局最优 O∈[Gₗ,Gᵤ]，条件最优 V∈[L,U]，相对真正最优解的可恢复份额至少为 (C−U)/(C−Gₗ)，至多为 min(1,(C−L)/(C−Gᵤ))。结论适用于这组尺寸、解码和前缀语义。H2 所述的训练收益需要另一组实验。</p>
<p><a href="https://github.com/L-Z-7/BOPO/tree/2739fbfe39a478755173c892b80c4b06f9f59b05/JSP">BOPO 官方模型及数据</a> · <a href="https://proceedings.mlr.press/v267/liao25a.html">BOPO 论文</a> · <a href="https://github.com/ScheduleOpt/benchmarks/blob/cee951e41cc96410e39e4e40c6eed4ae525e4892/jobshop/solutions/bks.json">公开工期上下界快照</a></p>
<h2>复核数据</h2>
<p><a href="per_instance.csv">贪心的 200 个前缀</a> · <a href="per_instance_k512.csv">512 选优的 80 个前缀</a> · <a href="reference_match.csv">逐实例参考值核对</a> · <a href="../h1_probe/results/">同前缀原始分叉</a> · <a href="../h1_bounds/results/steps.csv.gz">32,000 个贪心决策</a> · <a href="../h1_probe/results/same_machine_summary.json">同机替换统计</a></p>
<p><a href="../h1_probe/run_probe.py">贪心与同前缀采样</a> · <a href="../h1_bounds/k512/collect.py">K=512 选优</a> · <a href="prefix_solver.py">条件优化模型</a> · <a href="../h1_probe/propagation/certify.py">传播下界验证</a> · <a href="../h1_baseline/local_search/run.py">关键块搜索</a> · <a href="../h1_probe/intervene.py">配对干预</a> · <a href="../h1_bounds/results/diagnostics.png">关键路径诊断图</a></p>
<p>在工作区根目录运行以下命令，可从已保存的原始结果重放证据并重新生成两份逐例表。完整报告由 report.py 从表格、归因和干预结果生成。</p>
<pre>python h1_validation/check_conditional.py
python h1_validation/aggregate.py
python h1_validation/aggregate.py --k512</pre>
</html>"""
    (HERE/"H1_report.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    main()

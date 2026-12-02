"""Render the saved audit as a standalone HTML report; no training or inference."""
import json
from collections import Counter, defaultdict
from html import escape
from analysis.az_match_audit_20261202 import ROOT, OUT, board, PERMS, description

def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
def pct(x):return f'{100*x:.2f}%'
def label(m):return f"第{m['iteration']}轮 / "+({'random':'随机落子','initial':'初始网络'}.get(m['opponent'],f"MCTS{m['mcts_simulations']}"))

def board_svg(white,action,title):
    # A1 is the upper-left cell; displayed orientation matches the analysis indices.
    out=['<svg viewBox="0 0 380 400" role="img" aria-label="'+escape(title)+'"><rect width="380" height="400" rx="12" fill="#f7f2e7"/>',
         '<text x="190" y="28" text-anchor="middle" font-size="17">'+escape(title)+'</text>']
    for i in range(7):
        xy=70+40*i
        out += [f'<line x1="70" y1="{xy}" x2="310" y2="{xy}" stroke="#b7ad98"/>',
                f'<line x1="{xy}" y1="70" x2="{xy}" y2="310" stroke="#b7ad98"/>',
                f'<text x="{xy}" y="52" text-anchor="middle" font-size="14">{chr(65+i)}</text>',
                f'<text x="46" y="{xy+5}" text-anchor="middle" font-size="14">{i+1}</text>']
    for a,fill,stroke in [(24,'#202635','#202635'),(white,'white','#202635'),(action,'#202635','#d35b13')]:
        r,c=divmod(a,7);x,y=70+c*40,70+r*40
        out.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{fill}" stroke="{stroke}" stroke-width="4"/>')
        if a==action:out.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" fill="white" font-size="14">3</text>')
    out.append('<text x="190" y="355" text-anchor="middle" font-size="14">橙框黑子：模型的第三手回应</text></svg>')
    return ''.join(out)

def main():
    r=read('match-audit.json');p=read('symmetry-probe.json')
    finals=Counter();seqs=Counter();owners=defaultdict(list)
    for m in r['matches']:
        f=ROOT/'experiments/alphazero/runs'/m['run']/('games-'+m['opponent']+'.jsonl')
        for line in f.read_text().splitlines():
            g=json.loads(line);key=min(board(g['final_state'],t) for t in range(8));finals[key]+=1
            owners[key].append([m['run'],m['opponent'],g['pair'],g['candidate_side']])
            seqs[min(tuple(PERMS[t][a] for a in g['moves']) for t in range(8))]+=1
    pooled=dict(terminal_d4=description(finals),trajectory_d4=description(seqs),
        top_terminal_occurrences=[dict(count=n,games=owners[k]) for k,n in finals.most_common(5)])
    (OUT/'pooled-diversity.json').write_text(json.dumps(pooled,ensure_ascii=False,indent=2),encoding='utf-8')
    parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AZ-001 对战、耗时与棋谱对称性审计</title><style>
    body{font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif;color:#202635;max-width:1200px;margin:35px auto;padding:0 22px;background:#fafbfc}h1,h2{line-height:1.3}h2{margin-top:38px}table{border-collapse:collapse;width:100%;background:white;font-size:14px;margin:18px 0}td,th{border:1px solid #dce1e7;padding:8px 10px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf2f8}a{color:#225bb5}code{background:#eef0f3;padding:2px 5px}.lead{padding:18px;background:#eaf5ef;border-left:5px solid #297344}.boards{display:grid;grid-template-columns:1fr 1fr;gap:22px;max-width:820px}.note{color:#536174}svg{width:100%;font-family:"Microsoft YaHei",sans-serif}details{margin:18px 0}pre{white-space:pre-wrap;word-break:break-all;font-size:12px}.scroll{overflow:auto}@media(max-width:650px){.boards{grid-template-columns:1fr}}</style><h1>AZ-001：棋力、耗时与棋谱对称性审计</h1>
    <p>检查日期：2026-12-02（北京时间）。固定 N=7、K=2、胜平负目标。覆盖12组正式评估，共2400局及24局空棋盘检查；小规模 smoke 结果另列。所有正式棋谱均由原规则引擎重新回放核验。</p>
    <p class="lead">第40轮在 MCTS1024 上比第20轮提高9.25个百分点，配对95% bootstrap区间为 +3.00～+15.50个百分点，支持续训确有收益。没有发现大量重复中后盘。指定的 C3/E5 例子满足中心对称应手，但模型整体尚不严格保持中心对称。批量吞吐与单局延迟需要分别解读。</p>''']
    parts.append('<h2>1. 历次棋力与历史批量耗时</h2><p>每组正式评估200局；胜平负均从候选 AlphaZero 模型角度记录。得分率=(胜+0.5×平)/总局数。AlphaZero搜索预算均为64；初始网络对手也是64。耗时取主评估阶段，不含模型加载、空棋盘检查和复核。</p>')
    rows=[]
    for m in r['matches']:
        st=m['statistics']['overall'];tt=m['timing']
        rows.append([label(m),f"{st['wins']}/{st['draws']}/{st['losses']}",pct(st['score_rate']),
            f"{tt['candidate']['amortized_ms_per_decision']:.2f}" if tt else '未记录',
            f"{tt[m['opponent']]['amortized_ms_per_decision']:.2f}" if tt else '未记录',
            f"{m['mean_wall_seconds_per_game']:.3f}",f"{m['wall_seconds']:.2f}",m['seed']])
    parts.append('<div class="scroll">'+table(['模型 / 对手','胜/平/负','AZ得分率','AZ分摊毫秒/步','对手分摊毫秒/步','分摊秒/局','整组秒','开局种子'],rows)+'</div>')
    parts.append('<p><strong>这些毫秒/步是搜索总墙钟时间÷决策次数。</strong>AlphaZero在多个棋局之间合并推理，MCTS在CPU中依次搜索；秒/局也是整组吞吐的分摊值，并非单局从开始到结束的延迟。早期随机/初始网络对战没有分方计时日志，不能从总时间倒推出双方用时。不同种子的 MCTS256 与 MCTS1024 结果不是严格配对对照；20与40轮在同一预算下的比较才是。</p>')
    parts.append(table(['MCTS预算','第40轮−第20轮得分率','配对bootstrap 95%区间'],[[x['mcts_simulations'],f"{x['delta_score_percentage_points']:+.2f}个百分点",f"{x['paired_bootstrap_95_pp'][0]:+.2f}～{x['paired_bootstrap_95_pp'][1]:+.2f}个百分点"] for x in r['paired_differences']]))
    latest=[m for m in r['matches'] if m['mcts_simulations']==1024]
    parts.append(table(['MCTS1024 对照','执黑得分率','执白得分率','平均总手数','平均子差（候选方−对手）'],[[f"第{m['iteration']}轮",pct(m['statistics']['as_black']['score_rate']),pct(m['statistics']['as_white']['score_rate']),m['statistics']['mean_moves'],m['statistics']['mean_candidate_stone_margin']] for m in latest]))
    parts.append('<p>第40轮相对第20轮：败局33→13，执黑69%→82.5%，执白74.5%→79.5%。这是对同一基准对手的结果，不是第40轮与第20轮直接对战的胜率。bootstrap按100个开局对重采样20,000次；区间不代表不同训练随机种子之间的波动。</p>')
    parts.append('<h2>2. 补测：相同局面的单步延迟</h2><p>从第40轮对MCTS1024的棋谱中，在第3、8、16、24手各抽取6个不同局面（固定种子20261205），共24个。所有程序使用同一批局面，预热后逐个计时；GPU同步，未批处理。保持原搜索预算，没有训练。样本偏向仍可继续行棋的局面，不能直接与完整对局均值相等同。</p>')
    rows=[]
    for it,m in p['models'].items():
        t=m['single_position_latency'];rows.append([f'AZ第{it}轮 / 64次',f"{t['mean_ms']:.1f}",f"{t['median_ms']:.1f}",f"{t['p95_ms']:.1f}"])
    for b,m in p['mcts'].items():
        t=m['single_position_latency'];rows.append([f'MCTS{b}',f"{t['mean_ms']:.1f}",f"{t['median_ms']:.1f}",f"{t['p95_ms']:.1f}"])
    parts.append(table(['程序','平均毫秒/步','中位数','P95'],rows))
    parts.append('<p>当前单局接口下，AZ64约0.5秒/步，MCTS1024约0.13秒/步。第20与40轮网络结构相同；本次约8%的时差不能直接归因于棋力或网络规模。全部历史MCTS正式评估及本次补测均记录为接电；设备为 Ryzen 9 8945HX + RTX5060 Laptop，PyTorch 2.11.0+cu128。最新两组评估进程树平均约1个CPU核，峰值RSS约1.54～1.55GiB；PyTorch峰值已分配显存约40MiB。设备级GPU平均利用率约2.2%～2.5%，只是采样观测，不能单靠它证明瓶颈；更换高端GPU的实际收益需要另测。</p>')
    parts.append('<h2>3. 同质化检查：棋盘与整局路径分开统计</h2><p>D4去重将4种旋转和4种镜像视为等价，但保留黑白身份。中间局面还包含行动方、禁手/合法动作和引擎状态；终局按黑白子及死格比较。整局路径则要求所有落子顺序都对应。</p>')
    rows=[]
    for m in r['matches']:
        d=m['diversity'];rows.append([label(m),d['openings_exact']['unique'],d['openings_d4']['unique'],d['full_trajectory_d4']['unique'],d['terminal_board_exact']['unique'],d['terminal_board_d4']['unique'],d['terminal_board_d4']['max_frequency']])
    parts.append(table(['组别','100个开局：原样唯一','开局D4唯一','200条整局路径D4唯一','200个终局原样唯一','终局D4唯一','最多出现次数'],rows))
    parts.append('<p>所有MCTS正式组的终局和整局路径都各有200种，即使D4去重也无重复；随机对手亦如此。初始网络对手组有189种终局（冗余11/200=5.5%，最多重复3次）、196条唯一完整路径。这是少量可解释重复，尚无大量落入相同终局的证据。</p>')
    parts.append(f"<p>合并所有2400局（包含跨轮次重复测试）：D4唯一终局{pooled['terminal_d4']['unique']}个，冗余{pooled['terminal_d4']['repeated_excess']}局（4.0%），同一终局最多3次；唯一完整路径{pooled['trajectory_d4']['unique']}条，冗余10条（0.42%）。跨轮次故意复用开局，因此不能将这些重复全部视为模型退化。</p>")
    parts.append('<p>最新两组100个抽样开局分别只有99种原样局面、76种D4等价类；每个开局换色比赛两次是有意设计。第6手两组各有196种D4局面，第10手均为200种。没有中后盘大面积聚集，但若希望增加开局覆盖，可建立D4去重的固定开局库，另设旋转配对测试集，并保留现有旧基准以维持可比性。</p>')
    parts.append('<h2>4. 中心对称：真实棋谱与受控补测</h2><p>同一配置、同一行动方且完整局面旋转180°后完全一致，才比较下一手是否也旋转180°。两局颜色不会互换。最新两组中，AZ自然遇到的中心对称局面对各仅4对，均4/4应手对应；MCTS各有8对，均0/8对应。这些样本非常少，且MCTS含随机模拟，不能据此估计整体等变率。</p>')
    parts.append('<p><strong>你指定的例子：</strong>黑棋首手D4（中心），白棋C3或E5，轮到黑棋。坐标约定A1为图左上，C3与E5关于D4中心对称。</p>')
    rows=[]
    for it,m in p['models'].items():
        q=m['pairs'][0];rows.append([f'第{it}轮',q['action'],q['rotated_action'],'是' if q['symmetric'] else '否',f"{q['policy_total_variation']:.4f}",f"{q['value_abs_difference']:.4f}"])
    parts.append(table(['模型','D4→C3后的回应','D4→E5后的回应','应手中心对称','策略概率TV差异','价值绝对差'],rows))
    parts.append('<div class="boards">'+board_svg(16,11,'第40轮：D4 → C3 → E2')+board_svg(32,37,'第40轮：D4 → E5 → C6')+'</div>')
    parts.append('<p>最终落点对称不等于网络完全等变。将旋转后的策略概率转回原方向，TV=0代表分布完全相同；价值差使用[-1,1]胜平负价值标度，不是胜率百分点。第40轮的此例策略差异和价值差异小于第20轮。</p>')
    parts.append(table(['模型','24对实际局面补测：应手对应','平均策略TV差异','平均价值绝对差'],[[f'第{it}轮',f"{m['sample_rot180_matches']}/{m['sample_count']}",f"{m['sampled_policy_tv_mean']:.4f}",f"{m['sampled_value_abs_difference_mean']:.4f}"] for it,m in p['models'].items()]))
    parts.append('<p>补测24个真实局面及其中心对称版本，第20轮13/24、第40轮14/24应手对应；它们是诊断样本，不代表全空间比例。普通卷积网络加D4训练增强并不强制严格旋转等变；当前最大访问数并列时按最小行动编号选点，树内并列选择也依赖动作顺序，都会引入方向选择。多个应手可能棋力接近，因此不对应本身不等于错误走法，但策略分布与价值估计的不一致值得跟踪。</p>')
    parts.append('<p>MCTS1024在指定C3/E5例子各用32个种子补测，同种子下仅2/32选点严格中心对称。同一随机种子不是旋转映射后的随机路径；此数字不能拿来与确定性网络作棋力排序，也不足以证明其动作概率分布不对称。</p>')
    parts.append('<h2>5. 建议与边界</h2><p>保留第40轮作为当前基准：对更强MCTS对手的改进已有支持。下一步优先建立固定的D4去重开局集和独立的旋转/镜像配对诊断集；单独记录策略分布差异、价值差异和应手对应率。若探索D4推理平均，应另建实验并同时记录额外推理成本，不能直接与当前64次搜索混算。服务器选择依据自我对弈并发吞吐；人机对战体验依据单局延迟。</p><p>此次不修改规则、模型或训练配置。已验证模型与checkpoint在补测前后未变化。新增的分析脚本位于analysis/，没有改动checkpoint校验覆盖的alphazero/源码。</p>')
    parts.append('<h2>6. 复现与完整数据</h2><pre>.\\.venv-az\\Scripts\\python.exe -m analysis.az_match_audit_20261202\n.\\.venv-az\\Scripts\\python.exe -m analysis.az_symmetry_probe_20261202\n.\\.venv-az\\Scripts\\python.exe -m analysis.render_az_audit_20261202</pre><p><a href="match-audit.json">逐组完整审计数据</a> · <a href="symmetry-probe.json">补测逐局数据与环境</a> · <a href="pooled-diversity.json">跨组去重数据</a></p>')
    parts.append('<details><summary>原始运行目录</summary><ul>'+''.join(f'<li>{escape(label(m))}：<a href="../../runs/{m["run"]}/report.md">{m["run"]}</a></li>' for m in r['matches'])+'</ul></details>')
    parts.append('<details><summary>小规模smoke结果（不混入正式比较）</summary>'+table(['模型/对手','AZ模拟次数','局数','得分率','整组秒'],[[label(m),m['az_simulations'],m['statistics']['overall']['games'],pct(m['statistics']['overall']['score_rate']),f"{m['wall_seconds']:.2f}"] for m in r['small_runs']])+'</details></html>')
    (OUT/'report.html').write_text(''.join(parts),encoding='utf-8')
    print(OUT/'report.html')

if __name__=='__main__':main()

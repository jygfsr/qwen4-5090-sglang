# 构建中文 FR-Spec 热词表（32K）
# 用途：SGLang NEXTN 投机解码的 --speculative-token-map
# 原理：草稿头只对表内 32K 个 token 打分，表外的 token 永远提不出来。
#      原表基于英文语料，中文高频词缺失，导致中文接受长度只有 1.3。
import torch, collections, sys
from transformers import AutoTokenizer

model_dir = sys.argv[1] if len(sys.argv) > 1 else '/models/Qwen4-35B-A3B-NVFP4'
corpus    = sys.argv[2] if len(sys.argv) > 2 else '/tmp/zh.txt'
old_map   = sys.argv[3] if len(sys.argv) > 3 else '/frspec/frspec_32k.pt'
out_path  = sys.argv[4] if len(sys.argv) > 4 else '/tmp/frspec_zh32k.pt'
TARGET    = 32768

tk = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
old = [int(i) for i in torch.load(old_map, map_location='cpu', weights_only=True)]

txt = open(corpus, encoding='utf-8').read()
toks = tk.encode(txt)
freq = collections.Counter(toks)
print(f'语料 {len(toks)} token，不同 {len(freq)}')

# 1) 语料中频次 >=3 的先收（中文主体）
sel = [t for t, c in freq.most_common() if c >= 3]
# 2) 用原英文表补齐，保留 ASCII、代码、JSON、工具调用等结构 token
seen = set(sel)
for t in old:
    if len(sel) >= TARGET:
        break
    if t not in seen:
        sel.append(t)
        seen.add(t)
# 3) 仍不足则放宽到语料里出现过 1 次的
if len(sel) < TARGET:
    for t, c in freq.most_common():
        if len(sel) >= TARGET:
            break
        if t not in seen:
            sel.append(t)
            seen.add(t)

sel = list(dict.fromkeys(sel))[:TARGET]
sset, oset = set(sel), set(old)
hit_new = sum(1 for t in toks if t in sset) / len(toks)
hit_old = sum(1 for t in toks if t in oset) / len(toks)
print(f'新表 {len(sel)} 条，保留原表 {len(sset & oset)}/{len(oset)} ({len(sset & oset)/len(oset)*100:.1f}%)')
print(f'语料覆盖率：旧 {hit_old*100:.1f}% → 新 {hit_new*100:.1f}%')

torch.save(sel, out_path)
print('已写入', out_path)
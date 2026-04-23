# Inverting Multimodal Generative Programs from AI-Generated Videos
## 问题背景：为什么现在值得做
- 视频生成从 text-only 转变为 multimodal conditioning
- 参考图、参考视频、音频、nextshot、start/end frame 让“prompt”变成一整套生成程序
- prompt / workflow 已经是创作资产，不只是输入字符串

## Gap与困难之处
- Text：LLM/system prompt extraction 已有大量相关工作
- Image：prompt inversion / black-box prompt stealing 已形成完整研究路线
- Gap：video 领域暂无成熟、系统的同类研究
- 难点：
  - 一对多：同一视频对应多种 prompt
  - 隐式规划：真实系统可能先生成 storyboard / sub-prompts
  - reference 不可见：输出中无法看到原始参考图/参考文件
  - 多镜头一致性：角色、场景、运镜需跨镜头对齐
  - 音画联合：音频也可能是隐藏条件

## 研究问题与任务定义
### 研究问题
- RQ1：能否从生成视频恢复功能等价文本 prompt？
- RQ2：能否恢复关键 reference（图/视频/音频）？
- RQ3：长视频中，恢复 shot program 是否优于恢复单条全局 prompt？

### 定义三类任务
- single-shot T2V
- single-shot I2V
- multi-shot long video
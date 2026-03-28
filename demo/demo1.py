import os
import json
import re
import operator
from typing import List, Dict, TypedDict, Annotated, Union
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# --- 【环境与模型配置】 ---
# 强制关闭系统代理防止网络波动，使用 Qwen-Plus 模型
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

llm = ChatOpenAI(
    api_key=os.environ.get("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen3.5-plus",  # 建议使用稳定版 qwen-plus
    temperature=0.7,
    timeout=300
)


# --- 【状态定义】 ---
class AgentState(TypedDict):
    article_content: str
    outline: List[str]
    current_section_idx: int
    total_sections: int
    # Annotated[..., operator.add] 确保每个章节的剧本是累加到 full_script 而不是覆盖
    full_script: Annotated[List[dict], operator.add]
    current_draft: List[dict]
    feedback: str
    retry_count: int


# --- 【工具函数】 ---
def read_local_file(file_path: str) -> str:
    """读取本地txt或md文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return ""


def robust_json_parser(text: str) -> List[dict]:
    """强力 JSON 提取器，处理 Markdown 标签和多余文字"""
    try:
        # 寻找最外层的方括号
        match = re.search(r'\[\s*{.*}\s*\]', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return []
    except:
        return []


# --- 【节点定义】 ---

def outliner_node(state: AgentState):
    print("\n" + "═" * 80)
    print(" 🕵️‍♂️ 【节点: 研究员】正在解析文章并规划播客大纲...")
    print("═" * 80)

    prompt = f"""你是一个专业的播客制作人。请阅读以下内容，将其拆解为 3-5 个逻辑连贯的章节大纲。
    要求：每个大纲需简述该章节要讨论的核心点。
    仅输出大纲列表，每行一个。
    文章内容预览: {state['article_content'][:3000]} 
    """
    response = llm.invoke(prompt)
    outline = [l.strip() for l in response.content.split('\n') if len(l.strip()) > 5]

    print(f"✅ 大纲规划完毕，共 {len(outline)} 个章节：")
    for i, o in enumerate(outline):
        print(f"   {i + 1}. {o}")

    return {
        "outline": outline,
        "total_sections": len(outline),
        "current_section_idx": 0,
        "full_script": [],
        "retry_count": 0
    }


def writer_node(state: AgentState):
    idx = state["current_section_idx"]
    total = state["total_sections"]
    section = state["outline"][idx]

    print("\n" + "─" * 80)
    print(f" ✍️ 【节点: 编剧】正在创作章节 {idx + 1}/{total}: {section}")
    if state['feedback']:
        print(f" 💡 正在参考导演意见进行修改...")
    print("─" * 80)

    # 动态指令：解决中间章节说再见的问题
    if idx == 0:
        pos_ins = "这是【开场章节】。需包含节目名《PaperCast》、欢迎语以及对本期话题的引出。"
    elif idx == total - 1:
        pos_ins = "这是【最后章节】。需对全文总结，引导订阅，并说正式的再见。"
    else:
        pos_ins = f"这是【中间章节】（第{idx + 1}章）。严禁说‘大家好’、‘下期再见’等起结语，需直接讨论内容并保持话题衔接。"

    prompt = f"""你是一个播客编剧。为话题【{section}】写对口相声剧本。
    【位置要求】：{pos_ins}
    【历史反馈】：{state['feedback'] if state['feedback'] else "无"}

    角色设定：
    1. 主持人：好奇小白、爱吐槽。
    2. 专家：专业沉稳、幽默。

    要求输出 JSON 数组格式：[ {{"role": "主持人", "content": "...", "emotion": "happy", "pause": 0.5}} ]
    """

    response = llm.invoke(prompt)
    script = robust_json_parser(response.content)

    # --- 全量打印剧本生成结果 ---
    if script:
        print(f" ✅ 剧本生成成功 (共 {len(script)} 行):")
        for i, line in enumerate(script):
            role = line.get('role', '未知')
            content = line.get('content', '')
            emo = line.get('emotion', 'normal')
            print(f"    {i + 1:02d} | [{role}]: {content} ({emo})")
    else:
        print(" ❌ 剧本解析失败！原始输出内容：")
        print(response.content)

    return {"current_draft": script}


def director_node(state: AgentState):
    draft = state.get("current_draft", [])
    idx = state["current_section_idx"]
    total = state["total_sections"]

    print(f"\n 🎬 【节点: 导演】开始真实逻辑审核...")

    if not draft:
        return {"feedback": "JSON 解析失败，请检查格式并重新生成。", "retry_count": state["retry_count"] + 1}

    # 将当前剧本草稿转为文本供导演阅读
    draft_text = "\n".join([f"{l['role']}: {l['content']}" for l in draft])

    prompt = f"""你是一个苛刻的播客导演。请评估以下剧本片段：
    当前位置：第{idx + 1}章 / 总{total}章。

    审核标准：
    1. 连贯性：中间章节绝不能出现‘再见’、‘下期见’等收尾语。
    2. 趣味性：对话是否自然、是否有槽点？
    3. 覆盖度：是否讲清楚了本章核心点？

    评价结果请严格按此格式：
    分数：[0-100]
    建议：[详细建议]

    剧本内容：
    {draft_text}
    """

    response = llm.invoke(prompt)
    review_res = response.content

    # 解析分数
    score_match = re.search(r'分数[：:]\s*(\d+)', review_res)
    score = int(score_match.group(1)) if score_match else 0

    print(f" 📊 导演评分: {score}")
    print(f" 📝 评审报告详情:\n{'-' * 30}\n{review_res}\n{'-' * 30}")

    # 逻辑判断：满80分通过，或者重试过1次后强制放行
    if score >= 80 or state["retry_count"] >= 1:
        msg = "[通过]" if score >= 80 else "[强制通过 (已达重试上限)]"
        print(f" 🚀 {msg} 准予录入全案。")
        return {
            "full_script": draft,
            "feedback": "",
            "retry_count": 0,
            "current_section_idx": state["current_section_idx"] + 1,
            "current_draft": []
        }
    else:
        print(" 🔄 [打回] 正在请求编剧根据建议修改...")
        return {"feedback": review_res, "retry_count": state["retry_count"] + 1}


def human_review_node(state: AgentState):
    print("\n" + "✨ " * 30)
    print(" 【最终任务】所有章节已成功编排，等待人工最后点击“开始合成音频”。")
    print("✨ " * 30)
    return state


# --- 【构建工作流图】 ---

def decide_next(state: AgentState):
    # 如果有反馈，说明没过，重试
    if state["feedback"]:
        return "retry"
    # 如果当前章节处理完且还没到最后一章，继续下一章
    if state["current_section_idx"] < state["total_sections"]:
        return "next_section"
    # 全部完成，进人工审核
    return "final_review"


workflow = StateGraph(AgentState)

workflow.add_node("outliner", outliner_node)
workflow.add_node("writer", writer_node)
workflow.add_node("director", director_node)
workflow.add_node("human_review", human_review_node)

workflow.set_entry_point("outliner")
workflow.add_edge("outliner", "writer")
workflow.add_edge("writer", "director")
workflow.add_conditional_edges("director", decide_next, {
    "retry": "writer",
    "next_section": "writer",
    "final_review": "human_review"
})
workflow.add_edge("human_review", END)

# 使用持久化内存，支持断点续传
memory = MemorySaver()
app = workflow.compile(checkpointer=memory, interrupt_before=["human_review"])

# --- 【执行入口】 ---

if __name__ == "__main__":
    # 1. 指定你的长文章文件
    file_path = "context.txt"
    article_text = read_local_file(file_path)

    if not article_text:
        print("⚠️ 警告：未找到 context.txt 或内容为空，使用演示文本进行。")
        article_text = "这是一篇关于大模型 MLA 架构和 KV Cache 优化的深度技术文章。MLA 通过潜在注意力机制减少了参数占用..."

    # 线程 ID 标识，同一个 ID 可以恢复之前的进度
    config = {"configurable": {"thread_id": "papercast_session_001"}}

    print("\n🔥 PaperCast Pro 系统启动中...")

    try:
        # 运行工作流，stream 模式可以看到节点的逐步执行过程
        inputs = {"article_content": article_text, "retry_count": 0, "feedback": ""}
        for event in app.stream(inputs, config):
            pass

        # 获取最终状态并打印结果
        final_state = app.get_state(config)
        script = final_state.values.get("full_script", [])

        print("\n" + "═" * 80)
        print(f" 🎬 《PaperCast》本期剧本全案汇总 (共 {len(script)} 行)")
        print("═" * 80)
        for i, line in enumerate(script):
            print(f" {i + 1:02d} | {line['role']}: {line['content']}")

        print("\n[提示]: 请在上方预览结果，如果满意，可以进入 Phase 3 进行语音合成。")

    except Exception as e:
        print(f"❌ 系统运行异常: {e}")
"""
Phase 2 - Day 8: 多 Agent 协作模式

Day 4 你学了单个 Agent（ReAct 模式）。
但复杂任务需要多个 Agent 协作，就像一个团队：
  - 有人负责调研
  - 有人负责写代码
  - 有人负责审核
  - 有人负责协调

本文件内容：
  1. 为什么需要多 Agent
  2. 顺序模式（Sequential）
  3. 并行模式（Parallel）
  4. 层级模式（Hierarchical）
  5. 辩论模式（Debate）
  6. 实战：构建一个多 Agent 内容创作系统

运行方式: python 01_multi_agent_patterns.py
"""

import json
import time
from typing import Callable
from dataclasses import dataclass, field

# ============================================================
# 1. 为什么需要多 Agent
# ============================================================

print("=" * 60)
print("1. 为什么需要多 Agent")
print("=" * 60)

print("""
单 Agent 的局限：
  - 上下文窗口有限（一个 Agent 记不住太多）
  - 角色混乱（又要写代码又要审核，质量下降）
  - 复杂任务难以一步完成

多 Agent 的优势：
  - 专业分工（每个 Agent 专注一个角色）
  - 互相检查（一个写，一个审）
  - 并行处理（独立任务同时执行）
  - 可扩展（加新 Agent 就能加新能力）

  ┌─────────────────────────────────────────────────────┐
  │           多 Agent 协作模式                           │
  ├─────────────────────────────────────────────────────┤
  │                                                     │
  │  1. 顺序模式 (Sequential)                           │
  │     A → B → C → 结果                               │
  │     适合：流水线任务                                 │
  │                                                     │
  │  2. 并行模式 (Parallel)                             │
  │     ┌→ A ─┐                                        │
  │     │→ B ─┼→ 合并 → 结果                           │
  │     └→ C ─┘                                        │
  │     适合：独立子任务                                 │
  │                                                     │
  │  3. 层级模式 (Hierarchical)                         │
  │     Manager                                         │
  │     ├── Worker A                                    │
  │     ├── Worker B                                    │
  │     └── Worker C                                    │
  │     适合：复杂项目管理                               │
  │                                                     │
  │  4. 辩论模式 (Debate)                               │
  │     A ←→ B（多轮辩论）→ Judge → 结论               │
  │     适合：需要多角度分析                             │
  │                                                     │
  └─────────────────────────────────────────────────────┘
""")


# ============================================================
# 2. 基础设施：Agent 基类
# ============================================================

print("\n" + "=" * 60)
print("2. Agent 基类定义")
print("=" * 60)


@dataclass
class Message:
    """Agent 间通信的消息"""
    sender: str
    receiver: str
    content: str
    msg_type: str = "text"  # text, task, result, feedback
    metadata: dict = field(default_factory=dict)


class BaseAgent:
    """Agent 基类"""
    
    def __init__(self, name: str, role: str, system_prompt: str = ""):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.memory: list[Message] = []
    
    def receive(self, message: Message):
        """接收消息"""
        self.memory.append(message)
    
    def process(self, task: str) -> str:
        """处理任务（子类重写）"""
        raise NotImplementedError
    
    def send(self, receiver: str, content: str, msg_type: str = "text") -> Message:
        """发送消息"""
        msg = Message(
            sender=self.name,
            receiver=receiver,
            content=content,
            msg_type=msg_type,
        )
        return msg
    
    def __repr__(self):
        return f"Agent({self.name}, role={self.role})"


print("""
Agent 基类设计：
  - name: Agent 名称
  - role: 角色描述
  - memory: 消息历史
  - process(): 处理任务的核心方法
  - send/receive: 通信接口
""")


# ============================================================
# 3. 顺序模式（Sequential）
# ============================================================

print("\n" + "=" * 60)
print("3. 顺序模式 —— 流水线协作")
print("=" * 60)

print("""
顺序模式：Agent A 的输出是 Agent B 的输入。

  ┌──────┐    ┌──────┐    ┌──────┐    ┌──────┐
  │ 调研  │ →  │ 写作  │ →  │ 审核  │ →  │ 润色  │
  │Agent │    │Agent │    │Agent │    │Agent │
  └──────┘    └──────┘    └──────┘    └──────┘

适用场景：
  - 内容创作流水线
  - 代码生成 → 审核 → 测试
  - 数据处理管道
""")


class ResearchAgent(BaseAgent):
    """调研 Agent"""
    def process(self, task: str) -> str:
        # 模拟调研
        return f"[调研结果] 关于'{task}'的要点：1. 背景介绍 2. 核心概念 3. 应用场景 4. 未来趋势"


class WriterAgent(BaseAgent):
    """写作 Agent"""
    def process(self, task: str) -> str:
        # 模拟写作
        return f"[文章草稿] 基于调研结果撰写的文章：\n标题：深入理解{task}\n正文：这是一篇关于...的详细介绍。"


class ReviewerAgent(BaseAgent):
    """审核 Agent"""
    def process(self, task: str) -> str:
        # 模拟审核
        return f"[审核意见] 文章质量评分：8/10。建议：1. 增加代码示例 2. 补充参考链接"


class SequentialPipeline:
    """顺序执行管道"""
    
    def __init__(self, agents: list[BaseAgent]):
        self.agents = agents
    
    def run(self, initial_task: str) -> list[dict]:
        """按顺序执行所有 Agent"""
        results = []
        current_input = initial_task
        
        for agent in self.agents:
            print(f"  [{agent.name}] 处理中...")
            output = agent.process(current_input)
            results.append({
                "agent": agent.name,
                "input": current_input[:50] + "...",
                "output": output,
            })
            current_input = output  # 上一个的输出是下一个的输入
        
        return results


# 执行顺序管道
print("--- 执行顺序管道 ---")

pipeline = SequentialPipeline([
    ResearchAgent("研究员", "负责调研"),
    WriterAgent("作者", "负责写作"),
    ReviewerAgent("审核员", "负责审核"),
])

results = pipeline.run("RAG 技术")
print(f"\n  管道执行完成，共 {len(results)} 步:")
for r in results:
    print(f"    {r['agent']}: {r['output'][:60]}...")


# ============================================================
# 4. 并行模式（Parallel）
# ============================================================

print("\n" + "=" * 60)
print("4. 并行模式 —— 独立任务同时执行")
print("=" * 60)

print("""
并行模式：多个 Agent 同时处理独立子任务，最后合并结果。

  ┌──────────┐
  │  分发器   │
  └────┬─────┘
       │
  ┌────┼────┐
  ▼    ▼    ▼
 [A]  [B]  [C]  ← 并行执行
  │    │    │
  └────┼────┘
       ▼
  ┌──────────┐
  │  合并器   │
  └──────────┘

适用场景：
  - 多角度分析（技术、商业、法律）
  - 多语言翻译
  - 多源数据收集
""")


class TechAnalystAgent(BaseAgent):
    """技术分析 Agent"""
    def process(self, task: str) -> str:
        return f"[技术分析] {task}的技术可行性高，推荐使用 Python + FastAPI 技术栈。"


class BusinessAnalystAgent(BaseAgent):
    """商业分析 Agent"""
    def process(self, task: str) -> str:
        return f"[商业分析] {task}的市场需求旺盛，预计 ROI 为 300%，建议优先投入。"


class RiskAnalystAgent(BaseAgent):
    """风险分析 Agent"""
    def process(self, task: str) -> str:
        return f"[风险分析] {task}的主要风险：1. 数据隐私 2. 模型幻觉 3. 成本控制。"


class ParallelExecutor:
    """并行执行器"""
    
    def __init__(self, agents: list[BaseAgent]):
        self.agents = agents
    
    def run(self, task: str) -> dict:
        """并行执行所有 Agent（模拟）"""
        results = {}
        
        # 实际生产中用 asyncio 或线程池
        print(f"  并行执行 {len(self.agents)} 个 Agent...")
        for agent in self.agents:
            output = agent.process(task)
            results[agent.name] = output
        
        return results
    
    def run_and_merge(self, task: str, merger_fn: Callable = None) -> str:
        """并行执行并合并结果"""
        results = self.run(task)
        
        if merger_fn:
            return merger_fn(results)
        
        # 默认合并：拼接所有结果
        merged = "\n".join(f"- {name}: {output}" for name, output in results.items())
        return f"[综合分析]\n{merged}"


# 执行并行分析
print("--- 并行多角度分析 ---")

parallel = ParallelExecutor([
    TechAnalystAgent("技术分析师", "技术可行性分析"),
    BusinessAnalystAgent("商业分析师", "商业价值分析"),
    RiskAnalystAgent("风险分析师", "风险评估"),
])

merged_result = parallel.run_and_merge("AI 客服系统")
print(f"\n{merged_result}")


# ============================================================
# 5. 层级模式（Hierarchical）
# ============================================================

print("\n" + "=" * 60)
print("5. 层级模式 —— Manager + Workers")
print("=" * 60)

print("""
层级模式：一个 Manager Agent 负责分解任务、分配给 Worker、汇总结果。

  ┌─────────────────────────────────────────────────────┐
  │                                                     │
  │              ┌──────────┐                           │
  │              │ Manager  │ ← 理解任务、分配、汇总     │
  │              └────┬─────┘                           │
  │         ┌─────────┼─────────┐                      │
  │         ▼         ▼         ▼                      │
  │    ┌────────┐ ┌────────┐ ┌────────┐               │
  │    │Worker A│ │Worker B│ │Worker C│               │
  │    │(编码)  │ │(测试)  │ │(文档)  │               │
  │    └────────┘ └────────┘ └────────┘               │
  │                                                     │
  │  Manager 的职责：                                    │
  │    1. 分解复杂任务为子任务                           │
  │    2. 选择合适的 Worker                             │
  │    3. 监控执行进度                                   │
  │    4. 汇总和整合结果                                │
  │                                                     │
  └─────────────────────────────────────────────────────┘

适用场景：
  - 软件开发项目
  - 复杂报告生成
  - 多步骤数据处理
""")


class WorkerAgent(BaseAgent):
    """Worker Agent"""
    def __init__(self, name: str, role: str, skill: str):
        super().__init__(name, role)
        self.skill = skill
    
    def process(self, task: str) -> str:
        return f"[{self.name}] 完成任务: {task[:30]}... (技能: {self.skill})"


class ManagerAgent(BaseAgent):
    """Manager Agent —— 负责任务分解和分配"""
    
    def __init__(self, name: str, workers: list[WorkerAgent]):
        super().__init__(name, "项目经理")
        self.workers = {w.name: w for w in workers}
    
    def decompose_task(self, task: str) -> list[dict]:
        """分解任务（模拟 LLM 分解）"""
        # 实际中用 LLM 来分解
        subtasks = [
            {"description": f"编写{task}的核心代码", "assignee": "编码专家"},
            {"description": f"为{task}编写单元测试", "assignee": "测试专家"},
            {"description": f"编写{task}的使用文档", "assignee": "文档专家"},
        ]
        return subtasks
    
    def assign_and_execute(self, task: str) -> dict:
        """分解任务、分配执行、汇总结果"""
        print(f"  [Manager] 收到任务: {task}")
        
        # Step 1: 分解
        subtasks = self.decompose_task(task)
        print(f"  [Manager] 分解为 {len(subtasks)} 个子任务")
        
        # Step 2: 分配执行
        results = []
        for subtask in subtasks:
            assignee = subtask["assignee"]
            if assignee in self.workers:
                worker = self.workers[assignee]
                output = worker.process(subtask["description"])
                results.append({
                    "subtask": subtask["description"],
                    "worker": assignee,
                    "result": output,
                })
                print(f"    → {assignee}: 完成")
        
        # Step 3: 汇总
        summary = f"[Manager 汇总] 任务'{task}'已完成，共 {len(results)} 个子任务全部执行成功。"
        
        return {
            "task": task,
            "subtasks": results,
            "summary": summary,
        }


# 执行层级模式
print("--- 层级模式执行 ---")

manager = ManagerAgent("项目经理", [
    WorkerAgent("编码专家", "编写代码", "Python/FastAPI"),
    WorkerAgent("测试专家", "编写测试", "pytest/unittest"),
    WorkerAgent("文档专家", "编写文档", "Markdown/API docs"),
])

result = manager.assign_and_execute("用户认证模块")
print(f"\n  {result['summary']}")


# ============================================================
# 6. 辩论模式（Debate）
# ============================================================

print("\n" + "=" * 60)
print("6. 辩论模式 —— 多角度讨论得出结论")
print("=" * 60)

print("""
辩论模式：多个 Agent 从不同立场讨论，最后由 Judge 总结。

  ┌─────────────────────────────────────────────────────┐
  │                                                     │
  │  Round 1:                                           │
  │    正方: "应该用微服务架构，因为..."                  │
  │    反方: "单体架构更适合，因为..."                    │
  │                                                     │
  │  Round 2:                                           │
  │    正方: "针对反方的观点，我认为..."                  │
  │    反方: "正方忽略了..."                             │
  │                                                     │
  │  Judge:                                             │
  │    "综合双方观点，建议..."                           │
  │                                                     │
  └─────────────────────────────────────────────────────┘

适用场景：
  - 技术方案选型
  - 代码审查（多人 review）
  - 需要全面分析的决策
""")


class DebateAgent(BaseAgent):
    """辩论 Agent"""
    
    def __init__(self, name: str, stance: str, arguments: list[str]):
        super().__init__(name, f"辩手-{stance}")
        self.stance = stance
        self.arguments = arguments
        self.current_arg = 0
    
    def process(self, opponent_argument: str = "") -> str:
        """发表观点（考虑对方论点）"""
        if self.current_arg < len(self.arguments):
            arg = self.arguments[self.current_arg]
            self.current_arg += 1
            
            if opponent_argument:
                return f"[{self.name}] 针对对方'{opponent_argument[:20]}...'的观点，{arg}"
            return f"[{self.name}] {arg}"
        return f"[{self.name}] 我已陈述完所有观点。"


class JudgeAgent(BaseAgent):
    """裁判 Agent"""
    
    def process(self, debate_history: list[str]) -> str:
        """根据辩论历史做出判断"""
        return (
            f"[裁判总结] 经过 {len(debate_history)} 轮辩论，"
            f"双方都提出了有价值的观点。综合考虑，建议采用渐进式方案："
            f"先用单体快速验证，确认可行后再拆分微服务。"
        )


class DebateArena:
    """辩论场"""
    
    def __init__(self, agent_a: DebateAgent, agent_b: DebateAgent, judge: JudgeAgent):
        self.agent_a = agent_a
        self.agent_b = agent_b
        self.judge = judge
    
    def run(self, topic: str, rounds: int = 2) -> dict:
        """执行辩论"""
        print(f"  辩题: {topic}")
        print(f"  正方: {self.agent_a.name} | 反方: {self.agent_b.name}")
        print(f"  回合数: {rounds}")
        print()
        
        history = []
        last_b_arg = ""
        last_a_arg = ""
        
        for round_num in range(1, rounds + 1):
            print(f"  --- 第 {round_num} 轮 ---")
            
            # 正方发言
            a_response = self.agent_a.process(last_b_arg)
            history.append(a_response)
            print(f"  {a_response}")
            last_a_arg = a_response
            
            # 反方发言
            b_response = self.agent_b.process(last_a_arg)
            history.append(b_response)
            print(f"  {b_response}")
            last_b_arg = b_response
            print()
        
        # 裁判总结
        verdict = self.judge.process(history)
        print(f"  {verdict}")
        
        return {
            "topic": topic,
            "rounds": rounds,
            "history": history,
            "verdict": verdict,
        }


# 执行辩论
print("--- 辩论模式：微服务 vs 单体 ---")

pro_agent = DebateAgent("正方", "微服务", [
    "微服务架构支持独立部署，团队可以并行开发",
    "微服务可以针对不同服务选择最适合的技术栈",
])

con_agent = DebateAgent("反方", "单体", [
    "单体架构开发简单，初期效率高，不需要处理分布式复杂性",
    "对于小团队，微服务的运维成本远超收益",
])

judge = JudgeAgent("裁判", "技术决策者")

arena = DebateArena(pro_agent, con_agent, judge)
result = arena.run("AI 客服系统应该用微服务还是单体架构？", rounds=2)


# ============================================================
# 7. 实战：多 Agent 内容创作系统
# ============================================================

print("\n" + "=" * 60)
print("7. 实战：多 Agent 内容创作系统")
print("=" * 60)

print("""
综合运用多种模式，构建一个内容创作系统：

  用户输入主题
       │
       ▼
  [Manager] 分解任务
       │
       ├──→ [调研Agent] 收集资料（并行）
       ├──→ [大纲Agent] 生成大纲（并行）
       │
       ▼
  [写作Agent] 根据调研+大纲写文章（顺序）
       │
       ▼
  [审核Agent] 审核并给出修改建议（顺序）
       │
       ▼
  最终输出
""")


class ContentCreationSystem:
    """多 Agent 内容创作系统"""
    
    def __init__(self):
        self.research_agent = ResearchAgent("调研员", "收集资料")
        self.outline_agent = BaseAgent("大纲师", "生成大纲")
        self.writer_agent = WriterAgent("作者", "撰写文章")
        self.reviewer_agent = ReviewerAgent("审核员", "质量审核")
    
    def create_content(self, topic: str) -> dict:
        """创作内容的完整流程"""
        print(f"  主题: {topic}")
        print(f"  开始创作流程...\n")
        
        # Phase 1: 并行 - 调研 + 大纲
        print("  [Phase 1] 并行执行: 调研 + 大纲")
        research = self.research_agent.process(topic)
        outline = f"[大纲] 1. 引言 2. {topic}的核心概念 3. 实践应用 4. 总结"
        print(f"    调研: {research[:50]}...")
        print(f"    大纲: {outline[:50]}...")
        
        # Phase 2: 顺序 - 写作
        print("\n  [Phase 2] 顺序执行: 写作")
        combined_input = f"调研: {research}\n大纲: {outline}"
        draft = self.writer_agent.process(combined_input)
        print(f"    草稿: {draft[:50]}...")
        
        # Phase 3: 顺序 - 审核
        print("\n  [Phase 3] 顺序执行: 审核")
        review = self.reviewer_agent.process(draft)
        print(f"    审核: {review[:50]}...")
        
        return {
            "topic": topic,
            "research": research,
            "outline": outline,
            "draft": draft,
            "review": review,
            "status": "completed",
        }


# 执行
print("--- 多 Agent 内容创作 ---")
system = ContentCreationSystem()
result = system.create_content("LLM 应用开发最佳实践")
print(f"\n  创作完成! 状态: {result['status']}")


# ============================================================
# 8. 总结
# ============================================================

print("\n" + "=" * 60)
print("8. 总结")
print("=" * 60)

print("""
今天学了四种多 Agent 协作模式：

  模式      │ 特点              │ 适用场景          │ 框架支持
  ─────────┼──────────────────┼──────────────────┼──────────
  顺序      │ A→B→C 流水线     │ 内容创作、代码生成 │ CrewAI
  并行      │ 同时执行，合并    │ 多角度分析        │ AutoGen
  层级      │ Manager+Workers  │ 复杂项目          │ CrewAI
  辩论      │ 多轮讨论+裁判    │ 方案选型          │ AutoGen

主流多 Agent 框架：
  ┌─────────────────────────────────────────────────────┐
  │  框架      │ 特点                    │ 适合场景     │
  │  ─────────┼────────────────────────┼────────────  │
  │  CrewAI   │ 角色扮演、简单易用      │ 内容创作     │
  │  AutoGen  │ 对话驱动、灵活          │ 代码生成     │
  │  LangGraph│ 图结构、状态管理        │ 复杂工作流   │
  │  MetaGPT  │ SOP 驱动、软件开发      │ 代码项目     │
  └─────────────────────────────────────────────────────┘

关键理解：
  1. 多 Agent 不是银弹 —— 简单任务用单 Agent 就够
  2. Agent 间通信是关键 —— 消息格式要标准化
  3. 错误处理很重要 —— 一个 Agent 失败不能拖垮整个系统
  4. 成本要控制 —— 多 Agent = 多次 LLM 调用 = 更多费用

Phase 1 回顾：
  - Day 4 Agent 基础 → 今天的多 Agent 协作
  - Day 5 Prompt Engineering → Agent 的 system prompt 设计

下一个文件: Day 9 部署模式 —— 如何把 LLM 应用部署到生产环境
""")

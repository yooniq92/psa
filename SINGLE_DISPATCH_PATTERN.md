# Single Dispatch Tool Pattern Implementation

## 📋 개요

Single Dispatch Tool 패턴은 하나의 파라미터화된 도구로 여러 서브에이전트를 호출하는 아키텍처 패턴입니다. 이 문서는 personal-assistant-agents 프로젝트에 구현된 Single Dispatch Tool 패턴을 설명합니다.

## 🏗️ 아키텍처

### 기본 구조

```
User Request
    ↓
Main Agent (Supervisor)
    ↓
Single Dispatch Tool (`task`)
    ├─ agent_name: "calendar"/"email"/"research"/"writer"/"reviewer"
    └─ description: "Task description"
    ↓
Agent Registry (AGENT_REGISTRY)
    ↓
Selected Subagent
    ↓
Response
```

## 📁 구현 파일

### 1. Basic Single Dispatch (`agents/single_dispatch_supervisor.py`)

기본적인 Single Dispatch Tool 패턴 구현:

```python
@tool
def task(agent_name: str, description: str) -> str:
    """Launch an ephemeral subagent for a specific task."""
    agent = AGENT_REGISTRY[agent_name]
    result = agent.invoke({"messages": [HumanMessage(content=description)]})
    return result["messages"][-1].content
```

**특징:**
- 단일 `task` 도구로 모든 서브에이전트 호출
- 에이전트 레지스트리 기반 동적 라우팅
- Discovery 도구 제공 (`list_agents`, `search_agents`)

### 2. Advanced Single Dispatch (`agents/advanced_single_dispatch.py`)

Context Engineering을 적용한 고급 구현:

```python
@tool
def advanced_task(
    request: TaskRequest,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Advanced dispatch with Command pattern."""
    # Context preparation
    context_messages = prepare_subagent_context(...)
    # Execute subagent
    response = agent.invoke({"messages": context_messages})
    # Return Command to update state
    return Command(update={...})
```

**특징:**
- `ToolRuntime`과 `Command` 패턴 활용
- 공유 컨텍스트 관리 (`SharedContext`)
- 결과 자동 축적 및 상태 업데이트

## 🔑 핵심 개념

### 1. Agent Registry

```python
AGENT_REGISTRY = {
    "calendar": {
        "name": "calendar",
        "description": "Calendar management specialist",
        "capabilities": [...],
        "model": "gpt-4o-mini",
        "temperature": 0
    },
    "email": {...},
    "research": {...}
}
```

**장점:**
- 중앙화된 에이전트 관리
- 동적 확장 가능
- 팀 간 협업 용이

### 2. Agent Discovery

세 가지 discovery 메커니즘 제공:

#### a) 시스템 프롬프트 열거
```python
system_prompt = f"""
Available Agents:
- calendar: Calendar management
- email: Email communication
- research: Information gathering
"""
```

#### b) Discovery 도구
```python
@tool
def list_agents() -> str:
    """List all available agents"""

@tool
def search_agents(capability: str) -> str:
    """Search agents by capability"""
```

#### c) 추천 시스템
```python
@tool
def get_agent_recommendations(task: str) -> str:
    """Recommend suitable agents for a task"""
```

### 3. Context Engineering

#### Shared Context
```python
class SharedContext(TypedDict):
    user_profile: Dict[str, Any]
    project_context: str
    task_history: List[Dict[str, Any]]
    accumulated_results: Dict[str, Any]
    current_priority: str
```

#### Context Preparation
```python
def prepare_subagent_context(
    agent_config: AgentConfig,
    query: str,
    state: CustomState,
    max_messages: int = 10
) -> List[BaseMessage]:
    # 1. Add required shared context
    # 2. Filter relevant message history
    # 3. Respect max context length
    return optimized_messages
```

## 🔄 데이터 흐름

### Basic Flow

1. **User Request** → Main Agent
2. **Main Agent** analyzes and decides which agent to use
3. **Calls `task` tool** with `agent_name` and `description`
4. **Registry lookup** finds the appropriate agent
5. **Subagent execution** with isolated context
6. **Result return** to Main Agent
7. **Final response** to user

### Advanced Flow (with Context)

1. **User Request** with priority level
2. **Main Agent** gets agent recommendations
3. **Calls `advanced_task`** with `TaskRequest`
4. **Context preparation** based on agent requirements
5. **Subagent execution** with optimized context
6. **Output processing** and structuring
7. **Command return** to update main agent state
8. **State update** with accumulated results
9. **Final response** with enriched context

## 📊 패턴 비교

### Tool-per-Agent vs Single Dispatch Tool

| 측면 | Tool-per-Agent | Single Dispatch Tool |
|------|---------------|---------------------|
| **설정 복잡도** | 높음 (에이전트별 도구) | 낮음 (단일 도구) |
| **커스터마이징** | 에이전트별 세밀한 제어 | 표준화된 인터페이스 |
| **확장성** | 새 에이전트마다 코드 수정 | 레지스트리에 추가만 |
| **팀 협업** | 의존성 높음 | 독립적 개발 가능 |
| **타입 안전성** | 각 도구별 타입 정의 | 공통 인터페이스 |
| **Discovery** | 하드코딩 | 동적 탐색 가능 |

## 🚀 사용 예시

### Basic Single Dispatch

```python
from agents.single_dispatch_supervisor import run_single_dispatch_supervisor

# Simple task
result = run_single_dispatch_supervisor(
    "Schedule a meeting tomorrow at 2pm"
)

# Multi-agent task
result = run_single_dispatch_supervisor(
    "Schedule a meeting and send invitations"
)

# Agent discovery
result = run_single_dispatch_supervisor(
    "List all available agents"
)
```

### Advanced Single Dispatch

```python
from agents.advanced_single_dispatch import run_advanced_supervisor

# High priority task with context
result = run_advanced_supervisor(
    task="Schedule urgent board meeting and notify stakeholders",
    priority="high"
)

# Access shared context
shared_context = result['shared_context']
accumulated = shared_context['accumulated_results']
```

## 🧪 테스트

테스트 스크립트 실행:

```bash
# Run all tests
python test_single_dispatch.py

# Run specific test mode
python test_single_dispatch.py --mode basic
python test_single_dispatch.py --mode advanced
python test_single_dispatch.py --mode compare

# Verbose output
python test_single_dispatch.py --verbose
```

## 💡 주요 이점

### 1. **Context Isolation**
- 각 서브에이전트가 격리된 컨텍스트에서 실행
- 메인 에이전트의 대화 히스토리 비대화 방지
- 토큰 사용 최적화

### 2. **Dynamic Expansion**
```python
# Add new agent at runtime
AGENT_REGISTRY["translator"] = {
    "name": "translator",
    "description": "Translation specialist",
    "capabilities": ["translate", "detect_language"]
}
```

### 3. **Team Collaboration**
- 팀별로 독립적인 에이전트 개발
- 표준화된 인터페이스로 통합
- 중앙 레지스트리로 관리

### 4. **Intelligent Routing**
- 작업 설명 기반 자동 에이전트 추천
- Capability 기반 검색
- Priority 기반 실행 제어

## 🔧 확장 가능성

### 1. Agent Versioning
```python
AGENT_REGISTRY = {
    "calendar_v1": {...},
    "calendar_v2": {...}  # New version
}
```

### 2. Plugin System
```python
def register_agent_plugin(name: str, config: dict):
    """Dynamically register new agent plugins"""
    AGENT_REGISTRY[name] = config
```

### 3. Remote Agents
```python
AGENT_REGISTRY["remote_analyzer"] = {
    "type": "remote",
    "endpoint": "https://api.example.com/agent",
    "auth": "bearer_token"
}
```

### 4. Agent Composition
```python
@tool
def composite_task(agents: List[str], workflow: str) -> str:
    """Execute multiple agents in defined workflow"""
    results = []
    for agent in agents:
        result = task(agent, workflow)
        results.append(result)
    return combine_results(results)
```

## 📈 성능 고려사항

### 메모리 최적화
- 에이전트 인스턴스 캐싱 (싱글톤 패턴)
- 컨텍스트 길이 제한 (`max_context_length`)
- 선택적 컨텍스트 포함 (`requires_context`)

### 실행 최적화
- 병렬 실행 가능한 작업 식별
- 결과 캐싱 및 재사용
- Priority 기반 리소스 할당

## 🎯 Best Practices

1. **명확한 에이전트 설명**: Discovery가 잘 작동하도록 상세한 description 제공
2. **Capability 표준화**: 일관된 capability 명명 규칙 사용
3. **컨텍스트 최소화**: 필요한 컨텍스트만 전달
4. **에러 처리**: 각 에이전트별 에러 처리 로직 구현
5. **모니터링**: 추적 시스템으로 성능 모니터링

## 📚 참고 자료

- [LangChain Agent Documentation](https://python.langchain.com/docs/modules/agents/)
- [LangGraph Command Pattern](https://langchain-ai.github.io/langgraph/)
- Original implementation: `agents/traced_supervisor.py` (Tool-per-Agent pattern)
- Single Dispatch: `agents/single_dispatch_supervisor.py`
- Advanced: `agents/advanced_single_dispatch.py`
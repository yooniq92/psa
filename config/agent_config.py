"""
Pydantic models for agent configuration validation.
에이전트 설정의 유효성을 검증하고 타입 안전성을 보장합니다.
"""

import os
import re
from pathlib import Path
from typing import Optional, List, Dict, Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class DefaultsConfig(BaseModel):
    """기본 설정"""
    model: str = "gpt-4o-mini"
    temperature: float = 0
    max_tokens: Optional[int] = None


class SupervisorConfig(BaseModel):
    """Supervisor 에이전트 설정"""
    model: str = "gpt-4o-mini"
    temperature: float = 0
    
    @field_validator("model", mode="before")
    @classmethod
    def resolve_env_var(cls, v: str) -> str:
        """환경 변수 참조를 해석합니다. ${VAR:-default} 형식 지원"""
        return _resolve_env_var(v)
    
    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if not 0 <= v <= 2:
            raise ValueError("temperature must be between 0 and 2")
        return v


class AgentConfig(BaseModel):
    """개별 에이전트 설정"""
    name: str
    description: str
    capabilities: List[str] = Field(default_factory=list)
    model: str = "gpt-4o-mini"
    temperature: float = 0
    tools_module: Optional[str] = None
    tools_function: Optional[str] = None
    
    @field_validator("model", mode="before")
    @classmethod
    def resolve_env_var(cls, v: str) -> str:
        """환경 변수 참조를 해석합니다."""
        return _resolve_env_var(v)
    
    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if not 0 <= v <= 2:
            raise ValueError("temperature must be between 0 and 2")
        return v
    
    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("At least one capability is required")
        return v
    
    def to_registry_format(self) -> dict:
        """AGENT_REGISTRY 호환 형식으로 변환"""
        return {
            "name": self.name,
            "description": self.description,
            "capabilities": self.capabilities,
            "model": self.model,
            "temperature": self.temperature,
            "tools_module": self.tools_module,
            "tools_function": self.tools_function,
        }


class AgentsConfiguration(BaseModel):
    """전체 설정 구조"""
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    agents: Dict[str, AgentConfig] = Field(default_factory=dict)
    
    @model_validator(mode="after")
    def apply_defaults(self) -> "AgentsConfiguration":
        """에이전트에 기본값 적용"""
        for agent in self.agents.values():
            # 모델이 명시적으로 설정되지 않은 경우 기본값 사용
            if agent.model == "gpt-4o-mini" and self.defaults.model != "gpt-4o-mini":
                agent.model = self.defaults.model
        return self


def _resolve_env_var(value: str) -> str:
    """
    환경 변수 참조를 해석합니다.
    
    지원 형식:
    - ${VAR_NAME} - 환경 변수 값 (없으면 에러)
    - ${VAR_NAME:-default} - 환경 변수 값 또는 기본값
    """
    if not isinstance(value, str):
        return value
    
    # ${VAR:-default} 패턴 매칭
    pattern = r'\$\{([^}:]+)(?::-([^}]*))?\}'
    
    def replace_var(match):
        var_name = match.group(1)
        default_value = match.group(2)
        
        env_value = os.environ.get(var_name)
        
        if env_value is not None:
            return env_value
        elif default_value is not None:
            return default_value
        else:
            # 기본값이 없고 환경 변수도 없으면 원본 유지
            return match.group(0)
    
    return re.sub(pattern, replace_var, value)


# 설정 캐시
_config_cache: Optional[AgentsConfiguration] = None


def load_config(config_path: Optional[str] = None, reload: bool = False) -> AgentsConfiguration:
    """
    설정 파일을 로드하고 검증합니다.
    
    Args:
        config_path: 설정 파일 경로 (없으면 기본 경로 사용)
        reload: True면 캐시 무시하고 다시 로드
        
    Returns:
        AgentsConfiguration: 검증된 설정 객체
    """
    global _config_cache
    
    if _config_cache is not None and not reload:
        return _config_cache
    
    if config_path is None:
        # 기본 경로: config/agents.yaml
        config_path = Path(__file__).parent / "agents.yaml"
    else:
        config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)
    
    # Pydantic 모델로 검증
    _config_cache = AgentsConfiguration(**raw_config)
    
    return _config_cache


def get_agent_registry() -> Dict[str, dict]:
    """
    AGENT_REGISTRY 호환 형식의 딕셔너리를 반환합니다.
    기존 코드와의 호환성을 위해 제공됩니다.
    """
    config = load_config()
    return {
        name: agent.to_registry_format()
        for name, agent in config.agents.items()
    }


def get_supervisor_config() -> SupervisorConfig:
    """Supervisor 설정을 반환합니다."""
    config = load_config()
    return config.supervisor


# 편의를 위한 설정 리로드 함수
def reload_config() -> AgentsConfiguration:
    """설정을 다시 로드합니다."""
    return load_config(reload=True)

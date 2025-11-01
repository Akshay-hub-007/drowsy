from langgraph.graph import StateGraph, START, END, add_messages
from typing import Annotated, Dict, Any, List, Optional, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from datetime import datetime
import logging
from enum import Enum
from dotenv import load_dotenv
import os
import speech_recognition as sr

# === Speech Recognition Demo with Error Handling ===
r = sr.Recognizer()
with sr.Microphone() as source:
    print("Say something:")
    audio = r.listen(source)
    print("Recognizing...")
    try:
        print(r.recognize_google(audio))
    except sr.UnknownValueError:
        print("Sorry, I could not understand your speech.")
    except sr.RequestError as e:
        print(f"Could not request results; {e}")

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============= Enhanced State Management =============

class DriverStatus(str, Enum):
    """Enum for driver status levels"""
    AWAKE = "awake"
    DROWSY = "drowsy"
    DISTRACTED = "distracted"
    ALERT = "alert"
    UNKNOWN = "unknown"

class AlertLevel(str, Enum):
    """Alert levels for safety monitoring"""
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"

class EnhancedDriverState(BaseModel):
    """Enhanced state model with more comprehensive tracking"""
    messages: Annotated[List[BaseMessage], add_messages]
    driver_status: DriverStatus = DriverStatus.AWAKE
    alert_level: AlertLevel = AlertLevel.NORMAL
    active_task: Optional[str] = None
    tool_results: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    # Safety tracking
    drowsiness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    last_alert_time: Optional[datetime] = None
    consecutive_warnings: int = 0
    
    # Context tracking
    current_location: Optional[Dict[str, Any]] = None
    destination: Optional[str] = None
    trip_duration: Optional[float] = None
    
    # Conversation context
    conversation_context: List[str] = Field(default_factory=list)
    last_interaction_time: Optional[datetime] = None

# ============= Tool Definitions =============

# Import your existing tools
from add_tools import get_location

# Additional mock tools for demonstration
def get_weather(location: str) -> Dict[str, Any]:
    """Get weather information for a location"""
    return {
        "location": location,
        "temperature": "22°C",
        "conditions": "Clear",
        "visibility": "Good"
    }

def play_music(genre: str = "energetic") -> Dict[str, Any]:
    """Play music to help keep driver alert"""
    return {
        "action": "playing_music",
        "genre": genre,
        "status": "success"
    }

def send_alert(message: str, level: str = "warning") -> Dict[str, Any]:
    """Send safety alert to driver"""
    return {
        "alert_sent": True,
        "message": message,
        "level": level,
        "timestamp": datetime.now().isoformat()
    }

def suggest_rest_stop() -> Dict[str, Any]:
    """Suggest nearby rest stops"""
    return {
        "rest_stops": [
            {"name": "Highway Rest Area", "distance": "5 km"},
            {"name": "Service Station", "distance": "8 km"}
        ]
    }

# Collect all tools
tools = [
    get_location,
    get_weather,
    play_music,
    send_alert,
    suggest_rest_stop
]

# ============= Enhanced Model Configuration =============

class ModelConfig:
    """Configuration for the language model"""
    def __init__(self):
        self.model_name = os.getenv("MODEL_NAME", "gemini-1.5-flash")
        self.temperature = float(os.getenv("MODEL_TEMPERATURE", "0.3"))
        self.max_tokens = int(os.getenv("MAX_TOKENS", "150"))
        
    def get_model(self):
        """Get configured model instance"""
        return ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens
        )

# ============= Node Functions =============

def analyze_driver_state(state: EnhancedDriverState) -> EnhancedDriverState:
    """Analyze driver state and update safety metrics"""
    logger.info("Analyzing driver state...")
    
    # Check for drowsiness indicators in recent messages
    recent_messages = state.messages[-5:] if len(state.messages) > 5 else state.messages
    drowsiness_indicators = ["tired", "sleepy", "yawning", "heavy eyes", "drowsy"]
    
    for msg in recent_messages:
        if isinstance(msg, HumanMessage):
            content = msg.content.lower()
            if any(indicator in content for indicator in drowsiness_indicators):
                state.drowsiness_score = min(1.0, state.drowsiness_score + 0.3)
                state.driver_status = DriverStatus.DROWSY
                
    # Update alert level based on drowsiness score
    if state.drowsiness_score > 0.7:
        state.alert_level = AlertLevel.CRITICAL
        state.consecutive_warnings += 1
    elif state.drowsiness_score > 0.4:
        state.alert_level = AlertLevel.WARNING
    else:
        state.alert_level = AlertLevel.NORMAL
        state.consecutive_warnings = 0
    
    state.last_interaction_time = datetime.now()
    return state

def chat_with_context(state: EnhancedDriverState) -> Dict[str, Any]:
    """Enhanced chat function with context awareness"""
    config = ModelConfig()
    model = config.get_model()
    model_with_tools = model.bind_tools(tools=tools)
    
    # Build context-aware prompt
    prompt = f"""
You are an advanced in-car AI assistant focused on driver safety and assistance.

CRITICAL SYSTEM STATUS:
- Driver Status: {state.driver_status.value}
- Alert Level: {state.alert_level.value}
- Drowsiness Score: {state.drowsiness_score:.2f}
- Consecutive Warnings: {state.consecutive_warnings}

CONTEXT:
- Current Location: {state.current_location or "Unknown"}
- Destination: {state.destination or "Not set"}
- Last Alert: {state.last_alert_time or "None"}

SAFETY RULES:
1. If drowsiness_score > 0.7: IMMEDIATE safety intervention required
2. If alert_level is CRITICAL: Suggest immediate rest stop
3. Keep all responses under 2 sentences for safety
4. Use clear, direct language
5. Prioritize safety over all other functions

AVAILABLE TOOLS:
- get_location: Get current GPS location
- get_weather: Check weather conditions
- play_music: Play alerting music if drowsy
- send_alert: Send safety alerts
- suggest_rest_stop: Find nearby rest areas

Recent Conversation Context:
{' | '.join(state.conversation_context[-3:])}

Current Message: {state.messages[-1].content if state.messages else ""}

Respond appropriately, considering safety first:
"""
    
    try:
        response = model_with_tools.invoke(prompt)
        
        # Log the interaction
        logger.info(f"Assistant response: {response.content[:100]}...")
        
        # Update conversation context
        if response.content:
            state.conversation_context.append(response.content[:100])
            if len(state.conversation_context) > 10:
                state.conversation_context = state.conversation_context[-10:]
        
        return {"messages": response}
    
    except Exception as e:
        logger.error(f"Error in chat function: {e}")
        error_message = AIMessage(content="I'm having trouble processing that. Please try again.")
        return {"messages": error_message}

def safety_check(state: EnhancedDriverState) -> EnhancedDriverState:
    """Perform safety checks and interventions"""
    logger.info("Performing safety check...")
    
    if state.alert_level == AlertLevel.CRITICAL:
        # Critical intervention needed
        alert_message = HumanMessage(content="SAFETY ALERT: High drowsiness detected. Finding rest stops...")
        state.messages.append(alert_message)
        state.active_task = "finding_rest_stops"
        state.last_alert_time = datetime.now()
        
    elif state.alert_level == AlertLevel.WARNING and state.consecutive_warnings > 2:
        # Escalate warnings
        alert_message = HumanMessage(content="Warning: Multiple drowsiness indicators detected.")
        state.messages.append(alert_message)
        
    return state

def handle_tool_results(state: EnhancedDriverState) -> EnhancedDriverState:
    """Process and store tool results"""
    last_message = state.messages[-1]
    
    if hasattr(last_message, 'content') and last_message.content:
        # Store tool results for context
        state.tool_results["last_tool_call"] = {
            "timestamp": datetime.now().isoformat(),
            "content": last_message.content[:200]
        }
    
    return state

# ============= Routing Functions =============

def check_safety_needed(state: EnhancedDriverState) -> Literal["safety", "chat"]:
    """Check if safety intervention is needed"""
    if state.alert_level in [AlertLevel.WARNING, AlertLevel.CRITICAL]:
        return "safety"
    return "chat"

def check_tools_needed(state: EnhancedDriverState) -> Literal["tools", "post_process"]:
    """Check if tools need to be called"""
    if not state.messages:
        return "post_process"
    
    last_message = state.messages[-1]
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"
    return "post_process"

def should_continue(state: EnhancedDriverState) -> Literal["analyze", "end"]:
    """Determine if conversation should continue"""
    # Continue monitoring if driver is drowsy
    if state.driver_status == DriverStatus.DROWSY:
        return "analyze"
    return "end"

# ============= Graph Construction =============

def build_enhanced_graph() -> StateGraph:
    """Build the enhanced conversation graph"""
    
    # Initialize graph with enhanced state
    graph = StateGraph(EnhancedDriverState)
    
    # Initialize tool node
    tool_node = ToolNode(tools=tools)
    
    # Add nodes
    graph.add_node("analyze", analyze_driver_state)
    graph.add_node("safety", safety_check)
    graph.add_node("chat", chat_with_context)
    graph.add_node("tools", tool_node)
    graph.add_node("post_process", handle_tool_results)
    
    # Define edges
    graph.add_edge(START, "analyze")
    graph.add_conditional_edges(
        "analyze",
        check_safety_needed,
        {
            "safety": "safety",
            "chat": "chat"
        }
    )
    graph.add_edge("safety", "chat")
    graph.add_conditional_edges(
        "chat",
        check_tools_needed,
        {
            "tools": "tools",
            "post_process": "post_process"
        }
    )
    graph.add_edge("tools", "post_process")
    graph.add_conditional_edges(
        "post_process",
        should_continue,
        {
            "analyze": "analyze",
            "end": END
        }
    )
    
    return graph

# ============= Main Execution =============

def main():
    """Main execution function"""
    try:
        # Build and compile the graph
        graph = build_enhanced_graph()
        
        # Add memory for conversation persistence
        memory = MemorySaver()
        workflow = graph.compile(checkpointer=memory)
        
        # Example conversation scenarios
        test_scenarios = [
            {
                "message": "Where is my current location?",
                "driver_status": DriverStatus.AWAKE
            },
            {
                "message": "I'm feeling a bit tired, been driving for 3 hours",
                "driver_status": DriverStatus.AWAKE
            },
            {
                "message": "My eyes feel heavy, having trouble focusing",
                "driver_status": DriverStatus.DROWSY
            }
        ]
        
        # Run test scenarios
        for scenario in test_scenarios:
            print(f"\n{'='*50}")
            print(f"Testing: {scenario['message']}")
            print(f"{'='*50}")
            
            state = EnhancedDriverState(
                messages=[HumanMessage(content=scenario["message"])],
                driver_status=scenario["driver_status"]
            )
            
            # Run with thread_id for memory persistence
            config = {"configurable": {"thread_id": "driver_session_001"}}
            result = workflow.invoke(state, config)
            
            # Display results
            print(f"\nDriver Status: {result['driver_status']}")
            print(f"Alert Level: {result['alert_level']}")
            print(f"Drowsiness Score: {result['drowsiness_score']:.2f}")
            
            if result['messages']:
                last_ai_message = next(
                    (msg for msg in reversed(result['messages']) 
                     if isinstance(msg, AIMessage)), 
                    None
                )
                if last_ai_message:
                    print(f"Assistant: {last_ai_message.content}")
            
            print(f"Tool Results: {result.get('tool_results', {})}")
    
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()
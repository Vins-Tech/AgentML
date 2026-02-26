import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import tools
from tools.fix_column_names import fix_column_names, DataCleaningState
from tools.fill_missing_values import fill_missing_values
from tools.treat_outliers import treat_outliers
from tools.execute_python_code import execute_python_code

# Import LangChain/LangGraph
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent


def generate_data_context(df: pd.DataFrame, target_label: str) -> dict:
    """Generate comprehensive data context."""
    context = {}
    
    context['shape'] = {'rows': df.shape[0], 'columns': df.shape[1]}
    context['column_names'] = df.columns.tolist()
    context['dtypes'] = {col: str(dtype) for col, dtype in df.dtypes.items()}
    
    # Missing values
    null_counts = df.isnull().sum()
    null_pct = (null_counts / len(df) * 100).round(2)
    context['missing_values'] = {
        col: {'count': int(count), 'percentage': float(null_pct[col])}
        for col, count in null_counts.items() if count > 0
    }
    
    # Numeric stats
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    context['numeric_stats'] = {}
    for col in numeric_cols:
        context['numeric_stats'][col] = {
            'mean': float(df[col].mean()),
            'median': float(df[col].median()),
            'std': float(df[col].std()),
            'min': float(df[col].min()),
            'max': float(df[col].max()),
            'q1': float(df[col].quantile(0.25)),
            'q3': float(df[col].quantile(0.75)),
        }
    
    # Categorical info
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    context['categorical_info'] = {}
    for col in categorical_cols:
        unique_count = df[col].nunique()
        if col == target_label or unique_count <= 20:
            value_counts = df[col].value_counts().head(10).to_dict()
        else:
            value_counts = f"{unique_count} unique values"
        
        context['categorical_info'][col] = {
            'unique_count': int(unique_count),
            'value_counts': value_counts
        }
    
    return context


def data_preparation_node(state: dict) -> dict:
    """
    Data Preparation Node with full context in state.
    """
    print("\n" + "="*70)
    print("DATA PREPARATION NODE")
    print("="*70)
    
    state['current_node'] = 'data_preparation'
    
    # Create directories
    Path("data/cleaned").mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    
    node_logs = []
    node_logs.append("=== DATA PREPARATION NODE ===")
    node_logs.append(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    node_logs.append(f"Problem: {state['problem_statement']}")
    node_logs.append(f"Target: {state['target_label']}\n")
    
    try:
        # Load data
        print(f"Loading: {state['data_file_path']}")
        
        file_path = state['data_file_path']
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported format: {file_path}")
        
        node_logs.append(f"Loaded: {df.shape}")
        print(f"Shape: {df.shape}")
        
        # Generate context
        print("Generating context...")
        data_context = generate_data_context(df, state['target_label'])
        state['data_schema'] = data_context
        
        node_logs.append(f"Columns: {data_context['column_names']}")
        if data_context['missing_values']:
            node_logs.append(f"Nulls: {list(data_context['missing_values'].keys())}\n")
        
        # Create ReAct Agent
        print("Creating ReAct agent...")
        
        llm = ChatOllama(model="qwen2.5:7b", temperature=0)
        tools = [fix_column_names, fill_missing_values, treat_outliers, execute_python_code]
        agent = create_react_agent(llm, tools, state_schema=DataCleaningState)
        
        # Improved prompt - let LLM decide based on data
        prompt = f"""You are an expert data scientist. Analyze this dataset and clean it for machine learning.

CURRENT STATE:
Your state contains the full dataset and these live-updating statistics:
- shape: Current rows and columns
- column_names: Current column names
- dtypes: Data types of each column
- missing_values: Null count and percentage per column
- numeric_stats: Mean, median, std, min, max, Q1, Q3 for each numeric column
- categorical_info: Unique counts and value distributions for categorical columns

INITIAL DATA SNAPSHOT:
{json.dumps(data_context, indent=2)}

ML TASK:
Problem: {state['problem_statement']}
Target: {state['target_label']}
Type: {state['prediction_type']}

AVAILABLE TOOLS:
1. fix_column_names - Standardize column names (snake_case, lowercase, no special chars)
2. fill_missing_values(strategies) - Fill nulls with mean/median/mode/constant per column
3. treat_outliers(strategies) - Cap or remove outliers using IQR/zscore/percentile methods
4. execute_python_code(code, description) - Execute custom pandas/numpy code for edge cases

YOUR TASK:
Analyze the data and decide what cleaning is needed. Common issues to look for:
- Are column names clean and standardized?
- Are there missing values that need filling?
- Are there outliers that need treatment? (Consider: small dataset = cap, not remove; regression = outliers matter less)
- Are there any data quality issues requiring custom code?

After each tool execution, you'll see the UPDATED state with current statistics.
Use the tools as needed to prepare this data for ML. When cleaning is complete, end your response.

Begin your analysis and cleaning now."""

        # Run agent with full context in state
        print("Running agent...")
        node_logs.append("=== ReAct Agent Started ===\n")
        
        agent_state: DataCleaningState = {
            # Required by create_react_agent
            "messages": [{"role": "user", "content": prompt}],
            "remaining_steps": 10,  # Max iterations
            
            # Our custom fields
            "df": df,
            "logs": [],
            
            # Unpack all data context
            **data_context
        }
        
        result = agent.invoke(agent_state)
        
        # Extract results
        df_cleaned = result['df']
        tool_logs = result.get('logs', [])
        messages = result.get('messages', [])
        
        print(f"Agent finished - {len(tool_logs)} tools used")
        
        # Add tool logs
        node_logs.append(f"Tools executed: {len(tool_logs)}\n")
        for tool_log in tool_logs:
            node_logs.append(tool_log)
            node_logs.append("")
        
        # Save outputs
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        cleaned_path = f"data/cleaned/cleaned_data_{timestamp}.csv"
        df_cleaned.to_csv(cleaned_path, index=False)
        state['cleaned_data_path'] = cleaned_path
        
        node_logs.append(f"\nFinal: {df.shape} → {df_cleaned.shape}")
        node_logs.append(f"Nulls: {df.isnull().sum().sum()} → {df_cleaned.isnull().sum().sum()}")
        node_logs.append(f"Saved: {cleaned_path}")
        
        print(f"\nCleaned: {cleaned_path}")
        print(f"Shape: {df.shape} → {df_cleaned.shape}")
        print(f"Nulls: {df.isnull().sum().sum()} → {df_cleaned.isnull().sum().sum()}")
        
        # Save log
        log_path = f"logs/data_preparation_{timestamp}.txt"
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(node_logs))
        
        state['data_preparation_log_path'] = log_path
        state['node_logs'].append(f"Data prep: {log_path}")
        
        print(f"Log: {log_path}")
        
    except Exception as e:
        error = f"Failed: {str(e)}"
        print(f"ERROR: {error}")
        import traceback
        traceback.print_exc()
        node_logs.append(f"\nFATAL: {error}")
        state['error_log'].append(error)
        state['pipeline_status'] = 'failed'
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_path = f"logs/data_preparation_ERROR_{timestamp}.txt"
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(node_logs))
        state['data_preparation_log_path'] = log_path
    
    print("="*70 + "\n")
    return state
import pandas as pd
import numpy as np
from langchain_core.tools import tool
from typing import TypedDict, Annotated
import operator
import io
import sys
from contextlib import redirect_stdout


class DataCleaningState(TypedDict):
    """State for data cleaning agent with full data context."""
    df: pd.DataFrame
    logs: Annotated[list[str], operator.add]
    shape: dict
    column_names: list[str]
    dtypes: dict
    missing_values: dict
    numeric_stats: dict
    categorical_info: dict


@tool
def execute_python_code(state: DataCleaningState, code: str, description: str = "") -> dict:
    """
    Execute Python code on the dataframe for edge cases.
    
    IMPORTANT: pandas and numpy are ALREADY IMPORTED as 'pd' and 'np'.
    DO NOT write import statements - they will fail.
    Just write data manipulation code directly.
    
    SAFETY RESTRICTIONS:
    - No imports allowed
    - Only pandas (pd) and numpy (np) operations
    - Code runs in restricted namespace
    
    Args:
        state: Current state with dataframe
        code: Python code to execute. Must modify 'df' variable or create new columns.
              DO NOT include import statements.
        description: Brief description of what the code does
    
    Example code:
        "df['age'] = df['age'].astype(int)"
        "df = df[df['age'] > 0]"
        "df['date'] = pd.to_datetime(df['date'])"
    
    Returns updated state with modified df and log.
    """
    df = state['df'].copy()
    log_lines = ["=== execute_python_code ==="]
    
    if description:
        log_lines.append(f"Description: {description}")
    
    BLOCKED_MODULES = {
        'os', 'sys', 'subprocess', 'shutil', 'socket', 'urllib',
        'requests', 'eval', 'exec', 'compile', '__builtin__', 'builtins'
    }
    
    def safe_import(name, *args, **kwargs):
        import sys
        if name in BLOCKED_MODULES or name.startswith(tuple(BLOCKED_MODULES)):
            raise ImportError(f"Module '{name}' is not allowed for security reasons")
        if name in sys.modules:
            return sys.modules[name]
        raise ImportError(f"Importing new modules not allowed: {name}")
    
    safe_namespace = {
        'df': df,
        'pd': pd,
        'np': np,
        '__builtins__': {
            'len': len, 'range': range, 'enumerate': enumerate,
            'zip': zip, 'map': map, 'filter': filter,
            'sum': sum, 'max': max, 'min': min,
            'abs': abs, 'round': round, 'sorted': sorted,
            'reversed': reversed, 'all': all, 'any': any,
            'int': int, 'float': float, 'str': str,
            'bool': bool, 'list': list, 'dict': dict,
            'tuple': tuple, 'set': set, 'object': object,
            'print': print, 'isinstance': isinstance,
            'type': type, 'format': format,
            'getattr': getattr, 'hasattr': hasattr, 'setattr': setattr,
            '__import__': safe_import,
        }
    }
    
    stdout_capture = io.StringIO()
    
    try:
        with redirect_stdout(stdout_capture):
            exec(code, safe_namespace)
        
        df_modified = safe_namespace['df']
        output = stdout_capture.getvalue()
        
        log_lines.append("✓ Code executed successfully")
        if output:
            log_lines.append(f"Output:\n{output.strip()}")
        log_lines.append(f"Shape: {df.shape} → {df_modified.shape}")
        
        log = "\n".join(log_lines)
        return {
            "df": df_modified,
            "logs": [log],
            "shape": {'rows': df_modified.shape[0], 'columns': df_modified.shape[1]}
        }
    
    except Exception as e:
        log_lines.append(f"⚠️ Error executing code: {str(e)}")
        log_lines.append(f"Code attempted:\n{code}")
        log = "\n".join(log_lines)
        return {"df": df, "logs": [log]}
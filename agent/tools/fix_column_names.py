import re
import pandas as pd
from langchain_core.tools import tool
from typing import TypedDict, Annotated, Optional
from langchain_core.messages import AnyMessage
import operator


class DataCleaningState(TypedDict):
    """State for data cleaning agent with full data context."""
    # Required by create_react_agent
    messages: Annotated[list[AnyMessage], operator.add]
    remaining_steps: Optional[int]
    
    # Our custom fields
    df: pd.DataFrame
    logs: Annotated[list[str], operator.add]
    
    # Data context - updated after each tool
    shape: dict  # {'rows': int, 'columns': int}
    column_names: list[str]
    dtypes: dict  # {col: dtype_str}
    missing_values: dict  # {col: {'count': int, 'percentage': float}}
    numeric_stats: dict  # {col: {mean, median, std, min, max, q1, q3}}
    categorical_info: dict  # {col: {'unique_count': int, 'value_counts': dict/str}}


@tool
def fix_column_names(state: DataCleaningState) -> dict:
    """
    Cleans and standardizes all column names in the dataframe.
    
    Operations:
    - Strip whitespace
    - Convert camelCase to snake_case
    - Lowercase everything
    - Replace special characters with underscores
    - Remove consecutive underscores
    - Resolve duplicates
    
    Returns updated state with cleaned df and log.
    """
    df = state['df']
    original_columns = list(df.columns)
    new_columns = []
    log_lines = ["=== fix_column_names ==="]

    for col in original_columns:
        new_col = col.strip()
        new_col = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', new_col)
        new_col = new_col.lower()
        new_col = re.sub(r'[^a-z0-9_]', '_', new_col)
        new_col = re.sub(r'_+', '_', new_col)
        new_col = new_col.strip('_')
        new_columns.append(new_col)

    # Handle duplicates
    seen = {}
    final_columns = []
    for col in new_columns:
        if col in seen:
            seen[col] += 1
            final_columns.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            final_columns.append(col)

    changes = [
        f"  '{orig}' → '{new}'"
        for orig, new in zip(original_columns, final_columns)
        if orig != new
    ]

    if changes:
        log_lines.append(f"Renamed {len(changes)} column(s):")
        log_lines.extend(changes)
    else:
        log_lines.append("No column names needed fixing.")

    df.columns = final_columns
    log = "\n".join(log_lines)
    
    # Update state with new column names
    return {
        "df": df,
        "logs": [log],
        "column_names": df.columns.tolist()
    }
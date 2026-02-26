import pandas as pd
from langchain_core.tools import tool
from typing import TypedDict, Annotated, Dict, Any
import operator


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
def fill_missing_values(state: DataCleaningState, strategies: Dict[str, Dict[str, Any]]) -> dict:
    """
    Fill missing values in specified columns using different strategies.
    
    Args:
        state: Current state with dataframe
        strategies: Dict mapping column names to fill strategies
                   Format: {
                       "column_name": {
                           "strategy": "mean" | "median" | "mode" | "constant" | "ffill" | "bfill" | "drop",
                           "value": <optional, required if strategy is "constant">
                       }
                   }
    
    Returns updated state with filled df and log.
    """
    df = state['df'].copy()
    log_lines = ["=== fill_missing_values ==="]
    original_shape = df.shape
    
    for column, config in strategies.items():
        if column not in df.columns:
            log_lines.append(f"⚠️  Column '{column}' not found, skipping.")
            continue
        
        missing_count = df[column].isnull().sum()
        if missing_count == 0:
            log_lines.append(f"  {column}: No missing values, skipping.")
            continue
        
        strategy = config.get("strategy")
        
        try:
            if strategy == "mean":
                fill_value = df[column].mean()
                df[column] = df[column].fillna(fill_value)
                log_lines.append(f"  {column}: Filled {missing_count} nulls with mean ({fill_value:.2f})")
            
            elif strategy == "median":
                fill_value = df[column].median()
                df[column] = df[column].fillna(fill_value)
                log_lines.append(f"  {column}: Filled {missing_count} nulls with median ({fill_value:.2f})")
            
            elif strategy == "mode":
                fill_value = df[column].mode()[0]
                df[column] = df[column].fillna(fill_value)
                log_lines.append(f"  {column}: Filled {missing_count} nulls with mode ('{fill_value}')")
            
            elif strategy == "constant":
                fill_value = config.get("value")
                if fill_value is None:
                    log_lines.append(f"⚠️  {column}: 'constant' strategy requires 'value' parameter, skipping.")
                    continue
                df[column] = df[column].fillna(fill_value)
                log_lines.append(f"  {column}: Filled {missing_count} nulls with constant ({fill_value})")
            
            elif strategy == "ffill":
                df[column] = df[column].fillna(method='ffill')
                remaining = df[column].isnull().sum()
                log_lines.append(f"  {column}: Forward filled {missing_count - remaining} nulls ({remaining} remaining)")
            
            elif strategy == "bfill":
                df[column] = df[column].fillna(method='bfill')
                remaining = df[column].isnull().sum()
                log_lines.append(f"  {column}: Backward filled {missing_count - remaining} nulls ({remaining} remaining)")
            
            elif strategy == "drop":
                df = df.dropna(subset=[column])
                rows_dropped = original_shape[0] - df.shape[0]
                log_lines.append(f"  {column}: Dropped {rows_dropped} rows with missing values")
            
            else:
                log_lines.append(f"⚠️  {column}: Unknown strategy '{strategy}', skipping.")
        
        except Exception as e:
            log_lines.append(f"⚠️  {column}: Error applying {strategy} - {str(e)}")
    
    final_shape = df.shape
    log_lines.append(f"\nDataFrame shape: {original_shape} → {final_shape}")
    
    log = "\n".join(log_lines)
    
    # Update missing values context
    null_counts = df.isnull().sum()
    null_pct = (null_counts / len(df) * 100).round(2)
    updated_missing = {
        col: {'count': int(count), 'percentage': float(null_pct[col])}
        for col, count in null_counts.items() if count > 0
    }
    
    return {
        "df": df,
        "logs": [log],
        "shape": {'rows': df.shape[0], 'columns': df.shape[1]},
        "missing_values": updated_missing
    }
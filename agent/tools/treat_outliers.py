import pandas as pd
import numpy as np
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
def treat_outliers(state: DataCleaningState, strategies: Dict[str, Dict[str, Any]]) -> dict:
    """
    Detect and treat outliers in specified columns using different methods.
    
    Args:
        state: Current state with dataframe
        strategies: Dict mapping column names to outlier treatment strategy
                   Format: {
                       "column_name": {
                           "method": "iqr" | "zscore" | "percentile" | "custom",
                           "action": "cap" | "remove",
                           "lower": <optional, for percentile/custom>,
                           "upper": <optional, for percentile/custom>
                       }
                   }
    
    Returns updated state with treated df and log.
    """
    df = state['df'].copy()
    log_lines = ["=== treat_outliers ==="]
    original_shape = df.shape
    
    for column, config in strategies.items():
        if column not in df.columns:
            log_lines.append(f"⚠️  Column '{column}' not found, skipping.")
            continue
        
        if not pd.api.types.is_numeric_dtype(df[column]):
            log_lines.append(f"⚠️  {column}: Not numeric, skipping outlier treatment.")
            continue
        
        method = config.get("method")
        action = config.get("action", "cap")
        
        try:
            if method == "iqr":
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
            
            elif method == "zscore":
                mean = df[column].mean()
                std = df[column].std()
                lower_bound = mean - 3 * std
                upper_bound = mean + 3 * std
            
            elif method == "percentile":
                lower_pct = config.get("lower", 1)
                upper_pct = config.get("upper", 99)
                lower_bound = df[column].quantile(lower_pct / 100)
                upper_bound = df[column].quantile(upper_pct / 100)
            
            elif method == "custom":
                lower_bound = config.get("lower", -np.inf)
                upper_bound = config.get("upper", np.inf)
            
            else:
                log_lines.append(f"⚠️  {column}: Unknown method '{method}', skipping.")
                continue
            
            outliers_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
            outlier_count = outliers_mask.sum()
            
            if outlier_count == 0:
                log_lines.append(f"  {column}: No outliers detected using {method} method.")
                continue
            
            if action == "cap":
                df[column] = df[column].clip(lower=lower_bound, upper=upper_bound)
                log_lines.append(
                    f"  {column}: Capped {outlier_count} outliers using {method} "
                    f"(bounds: {lower_bound:.2f} to {upper_bound:.2f})"
                )
            
            elif action == "remove":
                df = df[~outliers_mask]
                rows_dropped = original_shape[0] - df.shape[0]
                log_lines.append(
                    f"  {column}: Removed {rows_dropped} rows with outliers using {method} "
                    f"(bounds: {lower_bound:.2f} to {upper_bound:.2f})"
                )
            
            else:
                log_lines.append(f"⚠️  {column}: Unknown action '{action}', skipping.")
        
        except Exception as e:
            log_lines.append(f"⚠️  {column}: Error treating outliers - {str(e)}")
    
    final_shape = df.shape
    log_lines.append(f"\nDataFrame shape: {original_shape} → {final_shape}")
    
    log = "\n".join(log_lines)
    
    # Update numeric stats after outlier treatment
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    updated_stats = {}
    for col in numeric_cols:
        updated_stats[col] = {
            'mean': float(df[col].mean()),
            'median': float(df[col].median()),
            'std': float(df[col].std()),
            'min': float(df[col].min()),
            'max': float(df[col].max()),
            'q1': float(df[col].quantile(0.25)),
            'q3': float(df[col].quantile(0.75)),
        }
    
    return {
        "df": df,
        "logs": [log],
        "shape": {'rows': df.shape[0], 'columns': df.shape[1]},
        "numeric_stats": updated_stats
    }
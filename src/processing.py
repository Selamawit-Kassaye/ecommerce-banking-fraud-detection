import pandas as pd
import numpy as np
import ipaddress
import logging
from typing import Union

# Configure logging for better traceability in production
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def ip_to_int(ip: Union[str, float, int]) -> int:
    """
    Converts a string IP address to its integer representation.
    
    Args:
        ip (str | float | int): The IP address.
        
    Returns:
        int: The integer value of the IP. Returns 0 if IP is invalid.
    """
    try:
        return int(ipaddress.ip_address(str(ip)))
    except Exception as e:
        logging.warning(f"Invalid IP encountered: {ip}. Error: {e}")
        return 0


def merge_with_geo(fraud_df: pd.DataFrame, ip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge fraud data with country data using an optimized range-based lookup.
    
    Args:
        fraud_df (pd.DataFrame): Data containing 'ip_address'.
        ip_df (pd.DataFrame): Data containing IP ranges and 'country'.
        
    Returns:
        pd.DataFrame: Merged dataframe with a validated 'country' column.
    """

    # Validation
    required_fraud = ['ip_address']
    required_ip = ['lower_bound_ip_address', 'upper_bound_ip_address', 'country']
    
    if not all(col in fraud_df.columns for col in required_fraud):
        raise ValueError(f"fraud_df missing required columns: {required_fraud}")
    if not all(col in ip_df.columns for col in required_ip):
        raise ValueError(f"ip_df missing required columns: {required_ip}")

    # Convert fraud IPs if needed
    if fraud_df['ip_address'].dtype == 'O':
        logging.info("Converting string IP addresses to integers...")
        fraud_df['ip_address'] = fraud_df['ip_address'].apply(ip_to_int)

    # Ensure IP range columns are numeric
    ip_df['lower_bound_ip_address'] = pd.to_numeric(ip_df['lower_bound_ip_address'], errors='coerce')
    ip_df['upper_bound_ip_address'] = pd.to_numeric(ip_df['upper_bound_ip_address'], errors='coerce')

    # Sort for merge_asof
    fraud_df = fraud_df.sort_values('ip_address')
    ip_df = ip_df.sort_values('lower_bound_ip_address')

    # Merge
    merged = pd.merge_asof(
        fraud_df,
        ip_df,
        left_on='ip_address',
        right_on='lower_bound_ip_address'
    )

    # Validate IP range
    merged['country'] = np.where(
        merged['ip_address'] <= merged['upper_bound_ip_address'],
        merged['country'],
        'Unknown'
    )

    merged['country'] = merged['country'].fillna('Unknown')

    logging.info("Geolocation merge completed successfully.")
    return merged


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes duplicates and logs the impact on dataset size.
    """
    initial_count = len(df)
    df = df.drop_duplicates()
    final_count = len(df)

    if initial_count > final_count:
        logging.info(f"Data Cleaning: Removed {initial_count - final_count} duplicate rows.")

    return df

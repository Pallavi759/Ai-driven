# timeline_builder.py

import pandas as pd
import os

def build_timeline_from_logs(df, time_col, event_cols, output_filename):
    """
    Builds a generic forensic timeline from a dataframe.
    """
    print("📅 Building forensic timeline...")

    required_cols = [time_col] + event_cols
    if not all(col in df.columns for col in required_cols):
        missing = [col for col in required_cols if col not in df.columns]
        print(f"❌ Error: Missing required columns for timeline: {missing}")
        print("Please check the column names in your log file and update them in main.py.")
        return

    # Create a descriptive event summary by joining the event columns
    df['event_summary'] = df[event_cols].astype(str).agg(' | '.join, axis=1)

    timeline = df[[time_col, 'event_summary']].sort_values(by=time_col)
    timeline.reset_index(drop=True, inplace=True)

    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    timeline.to_csv(output_filename, index=False)
    print(f"🧾 Timeline saved to: {output_filename}")
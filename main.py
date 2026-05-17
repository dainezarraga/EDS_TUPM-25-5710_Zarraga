import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

class SmartGridPipeline:
    def __init__(self, input_path, output_dir):
        self.input_path = input_path
        self.output_dir = output_dir
        self.raw_data = None
        self.df = None

    def ingest_data(self):
        """Module 1: Ingests the data with exception handling."""
        print("--- Ingesting Data ---")
        try:
            # Low_memory=False handles mixed types safely
            self.raw_data = pd.read_csv(self.input_path, sep=';', low_memory=False)
            print(f"Successfully loaded {len(self.raw_data)} rows.")
        except FileNotFoundError:
            print(f"[ERROR]: The file at {self.input_path} was not found.")
        except Exception as e:
            print(f"[ERROR]: Data ingestion failed: {e}")

    def clean_and_filter_data(self):
        """Module 2: Cleans, handles data types, and applies unique filter."""
        print("\n--- Cleaning & Slicing Data ---")
        if self.raw_data is None:
            print("[ERROR]: No data to clean. Run ingest_data() first.")
            return

        try:
            # Copy to avoid view warnings
            df_working = self.raw_data.copy()

            # Handle missing/null values and corrupted data types
            # Replacing standard dataset missing strings '?' with NaN
            df_working.replace('?', np.nan, inplace=True)
            df_working = df_working.dropna()

            # Convert Voltage and features to numeric using NumPy/Pandas
            df_working['Voltage'] = pd.to_numeric(df_working['Voltage'])
            df_working['Global_active_power'] = pd.to_numeric(df_working['Global_active_power'])

            # Combine Date and Time into a proper datetime object
            df_working['Datetime'] = pd.to_datetime(df_working['Date'] + ' ' + df_working['Time'], dayfirst=True)

            # --- YOUR UNIQUE FILTER LOGIC ---
            # Slicing for Q1 of 2008 to make your dataset mathematically unique
            start_date = '2008-01-01'
            end_date = '2008-03-31'
            self.df = df_working[(df_working['Datetime'] >= start_date) & (df_working['Datetime'] <= end_date)]
            
            print(f"Unique filter applied. Working slice: {len(self.df)} rows.")

            # Save the automated cleaned file to the data directory
            self.df.to_csv('data/dataset_cleaned.csv', index=False)
            print("Saved cleaned data to data/dataset_cleaned.csv")

        except Exception as e:
            print(f"[ERROR]: Data cleaning or filtering failed: {e}")

    def analyze_metrics(self):
        """Module 3: Computes Engineering Analytics using mandatory NumPy functions."""
        print("\n--- Computing Engineering Analytics ---")
        if self.df is None:
            print("[ERROR]: No cleaned data available for analysis.")
            return

        try:
            # Extract voltage column to a raw numpy array
            voltage_array = self.df['Voltage'].to_numpy()

            # Mandatory NumPy Statistical Calculations
            mean_v = np.mean(voltage_array)
            median_v = np.median(voltage_array)
            std_v = np.std(voltage_array)
            variance_v = np.var(voltage_array)

            print(f"--- Micro-grid Voltage Metrics (Q1 2008) ---")
            print(f"Mean Voltage: {mean_v:.2f} V")
            print(f"Median Voltage: {median_v:.2f} V")
            print(f"Standard Deviation: {std_v:.2f} V")
            print(f"Variance: {variance_v:.2f}")
            
            # (You can expand this section to look for outliers and skewness later!)

        except Exception as e:
            print(f"[ERROR]: Statistical computation failed: {e}")

    def generate_visualizations(self):
        """Module 4: Generates mandatory static and animated visualizations."""
        print("\n--- Generating Visualizations ---")
        if self.df is None:
            print("[ERROR]: No data available to visualize.")
            return

        try:
            # Create outputs directory if it doesn't exist
            os.makedirs(self.output_dir, exist_ok=True)

            # ==========================================================
            # STATIC GRAPH 1: Histogram (Voltage Distribution Profile)
            # ==========================================================
            plt.figure(figsize=(8, 5))
            plt.hist(self.df['Voltage'], bins=50, color='royalblue', edgecolor='black')
            plt.title('Micro-grid Voltage Distribution Profile (GRD-05)')
            plt.xlabel('Voltage (V)')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
            
            hist_path = os.path.join(self.output_dir, '1_voltage_distribution.png')
            plt.savefig(hist_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[SUCCESS]: Static Histogram saved to: {hist_path}")

            # ==========================================================
            # STATIC GRAPH 2: Boxplot (Outlier & Boundary Analysis)
            # ==========================================================
            plt.figure(figsize=(6, 6))
            plt.boxplot(self.df['Voltage'], patch_artist=True,
                        boxprops=dict(facecolor='lightblue', color='blue'),
                        medianprops=dict(color='red', linewidth=2))
            plt.title('Micro-grid Voltage Boundary & Outlier Analysis')
            plt.ylabel('Voltage (V)')
            plt.grid(True, alpha=0.3)

            box_path = os.path.join(self.output_dir, '2_voltage_boxplot.png')
            plt.savefig(box_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[SUCCESS]: Static Boxplot saved to: {box_path}")

            # ==========================================================
            # STATIC GRAPH 3: Heatmap (System Variable Correlations)
            # ==========================================================
            corr_features = ['Voltage', 'Global_active_power', 'Global_reactive_power', 'Global_intensity']
            for col in corr_features:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                
            corr_matrix = self.df[corr_features].corr(method='pearson')

            plt.figure(figsize=(8, 6))
            plt.imshow(corr_matrix, cmap='coolwarm', interpolation='nearest', vmin=-1, vmax=1)
            plt.colorbar(label='Pearson Correlation Coefficient')
            
            tick_marks = np.arange(len(corr_features))
            plt.xticks(tick_marks, corr_features, rotation=45, ha='right')
            plt.yticks(tick_marks, corr_features)
            plt.title('Smart Grid Telemetry Feature Correlation Matrix')

            for i in range(len(corr_features)):
                for j in range(len(corr_features)):
                    plt.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}",
                             ha="center", va="center", 
                             color="white" if abs(corr_matrix.iloc[i, j]) > 0.5 else "black")

            plt.tight_layout()
            heat_path = os.path.join(self.output_dir, '3_telemetry_heatmap.png')
            plt.savefig(heat_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[SUCCESS]: Static Heatmap saved to: {heat_path}")

            # ==========================================================
            # ANIMATED GRAPH 1: Chronological Stability Tracking (Line)
            # ==========================================================
            print("Generating Animation 1 (Time-Series Line Graph)...")
            # Creating a day column to animate daily trends progressively
            self.df['Day'] = self.df['Datetime'].dt.strftime('%Y-%m-%d')
            
            # To prevent animations from rendering laggy due to millions of data points,
            # we group by hour to create smooth chronological frames
            hourly_df = self.df.groupby(['Day', self.df['Datetime'].dt.hour])[corr_features].mean().reset_index()
            hourly_df.rename(columns={'Datetime': 'Hour'}, inplace=True)
            hourly_df = hourly_df.sort_values(by=['Day', 'Hour'])

            fig_line = px.line(
                hourly_df, 
                x="Hour", 
                y="Voltage", 
                animation_frame="Day",
                hover_data=["Global_active_power"],
                title="Daily Micro-grid Voltage Stability Variations (Hourly Average)",
                labels={"Hour": "Hour of the Day (0-23)", "Voltage": "Average Voltage (V)"}
            )
            fig_line.update_yaxes(range=[230, 250])  # Center focus around grid stability thresholds
            
            anim1_path = os.path.join(self.output_dir, '4_voltage_time_animation.html')
            fig_line.write_html(anim1_path)
            print(f"[SUCCESS]: Animated Line Graph saved to: {anim1_path}")

            # ==========================================================
            # ANIMATED GRAPH 2: Hourly Distribution Shifts (Histogram)
            # ==========================================================
            print("Generating Animation 2 (Distribution Shift)...")
            
            # 1. Create a copy of the dataframe to add time components safely
            df_sorted_hour = self.df.copy()
            df_sorted_hour['Hour_Num'] = df_sorted_hour['Datetime'].dt.hour
            df_sorted_hour['Hour_Str'] = df_sorted_hour['Hour_Num'].astype(str)
            
            # 2. Correctly sort by the numerical hour so frames play in order (0 to 23)
            df_sorted_hour = df_sorted_hour.sort_values(by='Hour_Num')

            fig_hist = px.histogram(
                df_sorted_hour,
                x="Voltage",
                animation_frame="Hour_Str",
                range_x=[220, 260],
                nbins=30,
                title="Hourly System Load Effects on Voltage Distribution",
                labels={"Voltage": "Grid Voltage (V)", "Hour_Str": "Hour of Day"}
            )
            
            anim2_path = os.path.join(self.output_dir, '5_distribution_shift_animation.html')
            fig_hist.write_html(anim2_path)
            print(f"[SUCCESS]: Animated Histogram saved to: {anim2_path}")

        except Exception as e:
            print(f"[ERROR]: Visualization generation failed: {e}")

if __name__ == "__main__":
    # Initialize pipeline object with your directories
    pipeline = SmartGridPipeline(
        input_path='data/dataset_original.csv', 
        output_dir='outputs'
    )
    
    # Execute the pipeline sequences sequentially
    pipeline.ingest_data()
    pipeline.clean_and_filter_data()
    pipeline.analyze_metrics()
    pipeline.generate_visualizations()
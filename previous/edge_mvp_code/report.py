"""
Interactive visualization module using Plotly for 3D trade-off analysis.

Generates interactive HTML reports with 3D scatter plots showing the
relationship between model size, latency, and accuracy.
"""
import argparse
import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


def classify_optimization(model_name):
    """Classify model by optimization type for color coding."""
    name_lower = model_name.lower()
    
    if 'baseline' in name_lower or 'fp32' in name_lower:
        return 'Baseline (FP32)'
    elif 'int8' in name_lower:
        return 'INT8 Quantization'
    elif 'fp16' in name_lower:
        return 'FP16 Quantization'
    elif 'dynamic' in name_lower:
        return 'Dynamic Quantization'
    elif 'prune' in name_lower or 'pruned' in name_lower:
        # Check if combined with quantization
        if 'int8' in name_lower:
            return 'Pruning + INT8'
        elif 'fp16' in name_lower:
            return 'Pruning + FP16'
        elif 'dynamic' in name_lower:
            return 'Pruning + Dynamic'
        else:
            return 'Pruning Only'
    else:
        return 'Other'


def create_3d_tradeoff_plot(df):
    """
    Create interactive 3D scatter plot: Size × Latency × Accuracy.
    
    Args:
        df: DataFrame with columns: size_mb, latency_mean_ms, accuracy, label
    
    Returns:
        Plotly Figure object
    """
    # Add optimization type classification
    df['optimization_type'] = df['label'].apply(classify_optimization)
    
    # Create 3D scatter plot
    fig = go.Figure()
    
    # Color palette for different optimization types
    color_map = {
        'Baseline (FP32)': '#636EFA',
        'Dynamic Quantization': '#EF553B',
        'FP16 Quantization': '#00CC96',
        'INT8 Quantization': '#AB63FA',
        'Pruning Only': '#FFA15A',
        'Pruning + Dynamic': '#19D3F3',
        'Pruning + FP16': '#FF6692',
        'Pruning + INT8': '#B6E880',
        'Other': '#CCCCCC'
    }
    
    # Add traces for each optimization type
    for opt_type in df['optimization_type'].unique():
        df_subset = df[df['optimization_type'] == opt_type]
        
        fig.add_trace(go.Scatter3d(
            x=df_subset['size_mb'],
            y=df_subset['latency_mean_ms'],
            z=df_subset['accuracy'] * 100,  # Convert to percentage
            mode='markers+text',
            name=opt_type,
            marker=dict(
                size=12,
                color=color_map.get(opt_type, '#CCCCCC'),
                line=dict(color='white', width=1),
                opacity=0.8
            ),
            text=df_subset['label'],
            textposition='top center',
            textfont=dict(size=9),
            hovertemplate=(
                '<b>%{text}</b><br>' +
                'Size: %{x:.3f} MB<br>' +
                'Latency: %{y:.4f} ms<br>' +
                'Accuracy: %{z:.2f}%<br>' +
                '<extra></extra>'
            )
        ))
    
    # Update layout
    fig.update_layout(
        title={
            'text': 'Interactive 3D Trade-off Analysis: Size × Latency × Accuracy',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'color': '#2C3E50'}
        },
        scene=dict(
            xaxis=dict(
                title='Model Size (MB)',
                backgroundcolor='rgb(240, 240, 240)',
                gridcolor='white',
                showbackground=True
            ),
            yaxis=dict(
                title='Latency (ms)',
                backgroundcolor='rgb(240, 240, 240)',
                gridcolor='white',
                showbackground=True
            ),
            zaxis=dict(
                title='Accuracy (%)',
                backgroundcolor='rgb(240, 240, 240)',
                gridcolor='white',
                showbackground=True
            ),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.3)
            )
        ),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='#CCCCCC',
            borderwidth=1
        ),
        hovermode='closest',
        width=1200,
        height=800,
        template='plotly_white'
    )
    
    return fig


def create_2d_comparison_plots(df):
    """Create supplementary 2D plots for detailed analysis."""
    
    # Size vs Latency
    fig1 = px.scatter(
        df, 
        x='size_mb', 
        y='latency_mean_ms',
        color='optimization_type',
        text='label',
        title='Model Size vs Latency',
        labels={'size_mb': 'Size (MB)', 'latency_mean_ms': 'Latency (ms)'},
        hover_data=['accuracy']
    )
    fig1.update_traces(textposition='top center', textfont_size=9)
    fig1.update_layout(height=500, template='plotly_white')
    
    # Size vs Accuracy
    fig2 = px.scatter(
        df,
        x='size_mb',
        y='accuracy',
        color='optimization_type',
        text='label',
        title='Model Size vs Accuracy',
        labels={'size_mb': 'Size (MB)', 'accuracy': 'Accuracy'},
        hover_data=['latency_mean_ms']
    )
    fig2.update_traces(textposition='top center', textfont_size=9)
    fig2.update_layout(height=500, template='plotly_white')
    
    # Latency comparison bar chart
    fig3 = px.bar(
        df.sort_values('latency_mean_ms'),
        x='label',
        y='latency_mean_ms',
        color='optimization_type',
        title='Latency Comparison',
        labels={'label': 'Model', 'latency_mean_ms': 'Mean Latency (ms)'}
    )
    fig3.update_layout(height=500, template='plotly_white', xaxis_tickangle=-45)
    
    return fig1, fig2, fig3


def generate_html_report(df, output_path):
    """Generate comprehensive HTML report with all visualizations."""
    
    # Create all figures
    fig_3d = create_3d_tradeoff_plot(df)
    fig_size_latency, fig_size_accuracy, fig_latency_bar = create_2d_comparison_plots(df)
    
    # Generate HTML with all plots
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Edge ML Optimization Report</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }}
        h1 {{
            color: #2C3E50;
            text-align: center;
            margin-bottom: 10px;
        }}
        .subtitle {{
            text-align: center;
            color: #7F8C8D;
            margin-bottom: 30px;
        }}
        .plot-container {{
            margin: 30px 0;
            border: 1px solid #E0E0E0;
            border-radius: 8px;
            padding: 20px;
            background: #FAFAFA;
        }}
        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        .metrics-table th, .metrics-table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #E0E0E0;
        }}
        .metrics-table th {{
            background: #667eea;
            color: white;
            font-weight: 600;
        }}
        .metrics-table tr:hover {{
            background: #F5F5F5;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            color: #95A5A6;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 Edge ML Optimization Report</h1>
        <p class="subtitle">Interactive Analysis of Model Compression Trade-offs</p>
        
        <div class="plot-container">
            <h2>3D Trade-off Explorer</h2>
            <p>Explore the relationship between model size, inference latency, and accuracy. 
            Hover over points for detailed metrics. Rotate and zoom to analyze from different angles.</p>
            <div id="plot-3d"></div>
        </div>
        
        <div class="plot-container">
            <h2>Detailed Comparisons</h2>
            <div id="plot-size-latency"></div>
            <div id="plot-size-accuracy"></div>
            <div id="plot-latency-bar"></div>
        </div>
        
        <div class="plot-container">
            <h2>📊 Metrics Summary</h2>
            <table class="metrics-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Size (MB)</th>
                        <th>Latency (ms)</th>
                        <th>Accuracy (%)</th>
                        <th>Optimization</th>
                    </tr>
                </thead>
                <tbody>
"""
    
    # Add table rows
    for _, row in df.iterrows():
        html_content += f"""
                    <tr>
                        <td><strong>{row['label']}</strong></td>
                        <td>{row['size_mb']:.3f}</td>
                        <td>{row['latency_mean_ms']:.4f}</td>
                        <td>{row['accuracy']*100:.2f}%</td>
                        <td>{row['optimization_type']}</td>
                    </tr>
"""
    
    html_content += """
                </tbody>
            </table>
        </div>
        
        <div class="footer">
            Generated by Edge MVP Platform | """ + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S') + """
        </div>
    </div>
    
    <script>
        // Render 3D plot
        var plot3d = """ + fig_3d.to_json() + """;
        Plotly.newPlot('plot-3d', plot3d.data, plot3d.layout);
        
        // Render 2D plots
        var plotSizeLatency = """ + fig_size_latency.to_json() + """;
        Plotly.newPlot('plot-size-latency', plotSizeLatency.data, plotSizeLatency.layout);
        
        var plotSizeAccuracy = """ + fig_size_accuracy.to_json() + """;
        Plotly.newPlot('plot-size-accuracy', plotSizeAccuracy.data, plotSizeAccuracy.layout);
        
        var plotLatencyBar = """ + fig_latency_bar.to_json() + """;
        Plotly.newPlot('plot-latency-bar', plotLatencyBar.data, plotLatencyBar.layout);
    </script>
</body>
</html>
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)


def main():
    p = argparse.ArgumentParser(description="Generate interactive Plotly visualizations")
    p.add_argument("--csv", required=True, help="Input CSV with benchmark results")
    p.add_argument("--outdir", required=True, help="Output directory for reports")
    p.add_argument("--html", default="report.html", help="HTML report filename")
    args = p.parse_args()

    # Load data
    df = pd.read_csv(args.csv)
    os.makedirs(args.outdir, exist_ok=True)

    # Extract model labels
    def label_from_path(p):
        name = os.path.basename(p).replace(".tflite", "").replace(".keras", "")
        return name

    df["label"] = df["model_path"].apply(label_from_path)
    df['optimization_type'] = df['label'].apply(classify_optimization)

    # Generate 3D interactive plot
    fig_3d = create_3d_tradeoff_plot(df)
    plot_3d_path = os.path.join(args.outdir, "tradeoff_3d.html")
    fig_3d.write_html(plot_3d_path)
    print(f"✓ Saved 3D interactive plot: {plot_3d_path}")

    # Generate comprehensive HTML report
    report_path = os.path.join(args.outdir, args.html)
    generate_html_report(df, report_path)
    print(f"✓ Saved comprehensive HTML report: {report_path}")
    
    print(f"\n📊 Report generated successfully!")
    print(f"   Open {report_path} in your browser to explore the results.")


if __name__ == "__main__":
    main()

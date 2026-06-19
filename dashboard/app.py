# File: dashboard/app.py
# Professional VoC Intelligence Dashboard - Updated for Dash 4.x

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State, callback
from pathlib import Path

# ─── Load Data ───────────────────────────────────────────

daily = pd.read_csv("data/processed/daily_with_incidents.csv")
incidents = pd.read_csv("data/incidents/incident_log.csv")
reviews_sentiment = pd.read_csv("data/processed/reviews_with_sentiment.csv")

daily['date_day'] = pd.to_datetime(daily['date_day'])
incidents['date'] = pd.to_datetime(incidents['date'])
reviews_sentiment['date'] = pd.to_datetime(reviews_sentiment['date'])

daily = daily.sort_values('date_day')
daily['sentiment_7d'] = daily['avg_sentiment'].rolling(7, min_periods=3, center=True).mean()

# ─── Calculate Metrics ───────────────────────────────────

total_reviews = len(reviews_sentiment)
date_range_start = reviews_sentiment['date'].min().strftime('%b %d, %Y')
date_range_end = reviews_sentiment['date'].max().strftime('%b %d, %Y')
num_topics = 59
overall_sentiment = reviews_sentiment['sentiment_signed'].mean()
pct_positive = (reviews_sentiment['sentiment_label'] == 'positive').mean() * 100
pct_negative = (reviews_sentiment['sentiment_label'] == 'negative').mean() * 100
pct_neutral = (reviews_sentiment['sentiment_label'] == 'neutral').mean() * 100

# ─── Initialize Dash App ─────────────────────────────────

app = dash.Dash(__name__, title="VoC Intelligence Platform")

# ─── Theme Styles ───────────────────────────────────────

light_theme = {
    'bg': '#ffffff',
    'surface': '#f8f9fa',
    'border': '#e5e7eb',
    'text_primary': '#1f2937',
    'text_secondary': '#6b7280',
    'accent': '#3b82f6',
    'positive': '#10b981',
    'negative': '#ef4444',
    'neutral': '#8b5cf6',
    'nav_bg': '#ffffff',
    'nav_border': '#e5e7eb'
}

dark_theme = {
    'bg': '#0f172a',
    'surface': '#1e293b',
    'border': '#334155',
    'text_primary': '#f1f5f9',
    'text_secondary': '#cbd5e1',
    'accent': '#60a5fa',
    'positive': '#10b981',
    'negative': '#f87171',
    'neutral': '#a78bfa',
    'nav_bg': '#1e293b',
    'nav_border': '#334155'
}

# ─── Dash Layout ─────────────────────────────────────────

app.layout = html.Div([
    
    dcc.Store(id='theme-store', data='light'),
    
    # ─── Top Navigation ───────────────────────────────────
    html.Div(id='navbar', children=[
        html.Div([
            html.Div([
                html.H1("Voice of Customer Intelligence", style={
                    'margin': 0,
                    'fontSize': '20px',
                    'fontWeight': '600',
                    'letterSpacing': '-0.5px'
                }),
                html.P("Real-time analysis of customer feedback", style={
                    'margin': '4px 0 0 0',
                    'fontSize': '13px',
                    'opacity': 0.7
                })
            ], style={'flex': 1}),
            
            html.Button(
                'Dark Mode',
                id='theme-toggle',
                n_clicks=0,
                style={
                    'background': 'transparent',
                    'border': '1px solid',
                    'padding': '8px 14px',
                    'borderRadius': '6px',
                    'cursor': 'pointer',
                    'fontSize': '12px',
                    'fontWeight': '500',
                    'transition': 'all 0.2s'
                }
            ),
        ], style={
            'display': 'flex',
            'justifyContent': 'space-between',
            'alignItems': 'center',
            'padding': '20px 32px',
            'width': '100%'
        })
    ], style={
        'borderBottom': '1px solid',
        'backgroundColor': light_theme['nav_bg'],
        'color': light_theme['text_primary'],
        'borderColor': light_theme['nav_border']
    }),
    
    # ─── Main Content ─────────────────────────────────────
    html.Div(id='main-container', children=[
        
        # ─── Hero Section ─────────────────────────────────
        html.Div([
            html.H2("Platform Overview", style={
                'fontSize': '18px',
                'fontWeight': '600',
                'marginBottom': '24px'
            }),
            
            html.Div([
                html.Div([
                    html.Div(f"{total_reviews:,}", style={
                        'fontSize': '32px',
                        'fontWeight': '700'
                    }),
                    html.Div("Total Reviews Analyzed", style={
                        'fontSize': '13px',
                        'marginTop': '6px',
                        'opacity': 0.7
                    })
                ], style={'textAlign': 'left'}),
                
                html.Div([
                    html.Div(f"{date_range_start} to {date_range_end}", style={
                        'fontSize': '13px',
                        'fontWeight': '500'
                    }),
                    html.Div("Time Period Covered", style={
                        'fontSize': '13px',
                        'marginTop': '4px',
                        'opacity': 0.7
                    })
                ], style={'textAlign': 'left'}),
                
                html.Div([
                    html.Div(f"{num_topics}", style={
                        'fontSize': '32px',
                        'fontWeight': '700'
                    }),
                    html.Div("Topics Identified", style={
                        'fontSize': '13px',
                        'marginTop': '6px',
                        'opacity': 0.7
                    })
                ], style={'textAlign': 'left'}),
                
                html.Div([
                    html.Div(f"{overall_sentiment:+.3f}", style={
                        'fontSize': '32px',
                        'fontWeight': '700'
                    }),
                    html.Div("Overall Sentiment", style={
                        'fontSize': '13px',
                        'marginTop': '6px',
                        'opacity': 0.7
                    })
                ], style={'textAlign': 'left'}),
                
            ], style={
                'display': 'grid',
                'gridTemplateColumns': 'repeat(4, 1fr)',
                'gap': '32px',
                'padding': '24px',
                'borderRadius': '8px',
                'border': '1px solid'
            })
        ], style={'marginBottom': '48px'}),
        
        # ─── Project Purpose ──────────────────────────────
        html.Div([
            html.H2("Business Context", style={
                'fontSize': '18px',
                'fontWeight': '600',
                'marginBottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.H3("The Challenge", style={
                        'fontSize': '14px',
                        'fontWeight': '600',
                        'margin': '0 0 8px 0'
                    }),
                    html.P(
                        "Every day, thousands of customers post reviews across app stores. These unstructured texts "
                        "contain critical insights about product quality, user experience, and service reliability — "
                        "but they're impossible to analyze manually.",
                        style={'margin': '0', 'fontSize': '13px', 'lineHeight': '1.6'}
                    )
                ], style={
                    'flex': 1,
                    'padding': '20px',
                    'borderRadius': '8px',
                    'border': '1px solid'
                }),
                
                html.Div([
                    html.H3("Our Solution", style={
                        'fontSize': '14px',
                        'fontWeight': '600',
                        'margin': '0 0 8px 0'
                    }),
                    html.P(
                        "This platform uses advanced NLP (natural language processing) to automatically extract "
                        "sentiment and discover complaint themes from thousands of reviews. Sentiment analysis quantifies "
                        "customer mood. Topic modeling reveals what customers are actually complaining about.",
                        style={'margin': '0', 'fontSize': '13px', 'lineHeight': '1.6'}
                    )
                ], style={
                    'flex': 1,
                    'padding': '20px',
                    'borderRadius': '8px',
                    'border': '1px solid'
                }),
                
                html.Div([
                    html.H3("Business Impact", style={
                        'fontSize': '14px',
                        'fontWeight': '600',
                        'margin': '0 0 8px 0'
                    }),
                    html.P(
                        "Decision-makers use these insights to: (1) prioritize engineering fixes for high-impact issues, "
                        "(2) monitor how customer perception changes after service incidents, (3) track sentiment trends "
                        "as a leading indicator of churn risk, and (4) measure the business impact of product releases.",
                        style={'margin': '0', 'fontSize': '13px', 'lineHeight': '1.6'}
                    )
                ], style={
                    'flex': 1,
                    'padding': '20px',
                    'borderRadius': '8px',
                    'border': '1px solid'
                }),
                
            ], style={
                'display': 'grid',
                'gridTemplateColumns': 'repeat(3, 1fr)',
                'gap': '24px'
            })
        ], style={'marginBottom': '48px'}),
        
        # ─── Customer Sentiment Overview ──────────────────
        html.Div([
            html.H2("Sentiment Analysis", style={
                'fontSize': '18px',
                'fontWeight': '600',
                'marginBottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.Div(f"{pct_positive:.1f}%", style={
                        'fontSize': '28px',
                        'fontWeight': '700',
                        'color': light_theme['positive']
                    }),
                    html.Div("Positive", style={
                        'fontSize': '12px',
                        'marginTop': '4px',
                        'opacity': 0.7
                    })
                ], style={
                    'padding': '16px',
                    'borderRadius': '8px',
                    'textAlign': 'center',
                    'border': '1px solid'
                }),
                
                html.Div([
                    html.Div(f"{pct_neutral:.1f}%", style={
                        'fontSize': '28px',
                        'fontWeight': '700',
                        'color': light_theme['neutral']
                    }),
                    html.Div("Neutral", style={
                        'fontSize': '12px',
                        'marginTop': '4px',
                        'opacity': 0.7
                    })
                ], style={
                    'padding': '16px',
                    'borderRadius': '8px',
                    'textAlign': 'center',
                    'border': '1px solid'
                }),
                
                html.Div([
                    html.Div(f"{pct_negative:.1f}%", style={
                        'fontSize': '28px',
                        'fontWeight': '700',
                        'color': light_theme['negative']
                    }),
                    html.Div("Negative", style={
                        'fontSize': '12px',
                        'marginTop': '4px',
                        'opacity': 0.7
                    })
                ], style={
                    'padding': '16px',
                    'borderRadius': '8px',
                    'textAlign': 'center',
                    'border': '1px solid'
                }),
                
            ], style={
                'display': 'grid',
                'gridTemplateColumns': 'repeat(3, 1fr)',
                'gap': '16px',
                'marginBottom': '24px'
            }),
            
            dcc.Graph(id='sentiment-timeline', style={'marginBottom': '24px'})
            
        ], style={'marginBottom': '48px'}),
        
        # ─── Review Volume ────────────────────────────────
        html.Div([
            html.H2("Review Volume Trends", style={
                'fontSize': '18px',
                'fontWeight': '600',
                'marginBottom': '20px'
            }),
            
            dcc.Graph(id='volume-chart')
            
        ], style={'marginBottom': '48px'}),
        
        # ─── Key Insights ─────────────────────────────────
        html.Div([
            html.H2("Key Findings", style={
                'fontSize': '18px',
                'fontWeight': '600',
                'marginBottom': '20px'
            }),
            
            html.Div([
                html.Div([
                    html.H3("Incident Impact", style={
                        'fontSize': '14px',
                        'fontWeight': '600',
                        'margin': '0 0 12px 0'
                    }),
                    html.P(
                        "On June 12, 2026, a major service outage caused sentiment to drop by 0.19 points "
                        "(from +0.10 baseline to -0.08 during incident). This correlation is statistically "
                        "significant (p = 0.0044), proving that service quality directly impacts public perception.",
                        style={'margin': '0', 'fontSize': '13px', 'lineHeight': '1.6'}
                    )
                ], style={
                    'padding': '20px',
                    'borderRadius': '8px',
                    'borderLeft': '4px solid'
                }),
                
                html.Div([
                    html.H3("Top Complaint Themes", style={
                        'fontSize': '14px',
                        'fontWeight': '600',
                        'margin': '0 0 12px 0'
                    }),
                    html.P(
                        "Analysis of 5,000 negative reviews revealed 59 distinct complaint themes. "
                        "Top issues: account suspensions/disabling (Topics 7-15, 28% of negative reviews), "
                        "app crashes and bugs (Topics 12, 30, 50-53, 15%), and excessive ads (Topics 6, 18, 19%).",
                        style={'margin': '0', 'fontSize': '13px', 'lineHeight': '1.6'}
                    )
                ], style={
                    'padding': '20px',
                    'borderRadius': '8px',
                    'borderLeft': '4px solid'
                }),
                
                html.Div([
                    html.H3("Recommended Action", style={
                        'fontSize': '14px',
                        'fontWeight': '600',
                        'margin': '0 0 12px 0'
                    }),
                    html.P(
                        "Prioritize reducing account suspension rates and improving appeal process transparency. "
                        "These two issues alone account for approximately 2,000 complaints. A 50% reduction in "
                        "suspension-related complaints would likely improve overall sentiment by +0.08 points.",
                        style={'margin': '0', 'fontSize': '13px', 'lineHeight': '1.6'}
                    )
                ], style={
                    'padding': '20px',
                    'borderRadius': '8px',
                    'borderLeft': '4px solid'
                }),
                
            ], style={
                'display': 'grid',
                'gridTemplateColumns': '1fr',
                'gap': '16px'
            })
        ], style={'marginBottom': '48px'}),
        
        # ─── Footer ────────────────────────────────────────
        html.Div([
            html.P(
                f"Data updated: {daily['date_day'].max().strftime('%B %d, %Y')} | "
                f"Analysis covers {len(daily)} days | "
                f"Based on {total_reviews:,} customer reviews",
                style={
                    'margin': '0',
                    'fontSize': '12px',
                    'textAlign': 'center',
                    'opacity': 0.6
                }
            )
        ], style={
            'paddingTop': '32px',
            'borderTop': '1px solid',
            'marginTop': '48px'
        })
        
    ], style={
        'padding': '40px 32px',
        'minHeight': 'calc(100vh - 80px)'
    })
    
], style={
    'fontFamily': 'Inter, -apple-system, BlinkMacSystemFont, sans-serif',
    'minHeight': '100vh'
})


# ─── Callbacks ───────────────────────────────────────────

@callback(
    Output('theme-store', 'data'),
    Input('theme-toggle', 'n_clicks'),
    State('theme-store', 'data'),
    prevent_initial_call=False
)
def toggle_theme(n_clicks, current_theme):
    if n_clicks == 0:
        return 'light'
    return 'dark' if current_theme == 'light' else 'light'


@callback(
    Output('navbar', 'style'),
    Output('main-container', 'style'),
    Output('theme-toggle', 'children'),
    Output('theme-toggle', 'style'),
    Input('theme-store', 'data'),
    prevent_initial_call=False
)
def update_theme(theme):
    if theme == 'dark':
        current = dark_theme
        button_text = 'Light Mode'
    else:
        current = light_theme
        button_text = 'Dark Mode'
    
    navbar_style = {
        'borderBottom': f"1px solid {current['nav_border']}",
        'backgroundColor': current['nav_bg'],
        'color': current['text_primary']
    }
    
    main_style = {
        'padding': '40px 32px',
        'minHeight': 'calc(100vh - 80px)',
        'backgroundColor': current['bg'],
        'color': current['text_primary']
    }
    
    button_style = {
        'background': 'transparent',
        'border': f"1px solid {current['border']}",
        'color': current['text_primary'],
        'padding': '8px 14px',
        'borderRadius': '6px',
        'cursor': 'pointer',
        'fontSize': '12px',
        'fontWeight': '500',
        'transition': 'all 0.2s'
    }
    
    return navbar_style, main_style, button_text, button_style


@callback(
    Output('sentiment-timeline', 'figure'),
    Input('theme-store', 'data'),
    prevent_initial_call=False
)
def update_sentiment_chart(theme):
    current = dark_theme if theme == 'dark' else light_theme
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=daily['date_day'],
        y=daily['sentiment_7d'],
        mode='lines',
        name='7-Day Average',
        line=dict(color=current['accent'], width=3),
        fill='tozeroy',
        fillcolor=f"rgba({int(current['accent'][1:3], 16)}, {int(current['accent'][3:5], 16)}, {int(current['accent'][5:7], 16)}, 0.1)",
        hovertemplate='<b>%{x|%b %d}</b><br>Sentiment: %{y:.3f}<extra></extra>'
    ))
    
    # Incident markers
    for _, inc in incidents.iterrows():
        fig.add_vline(
            x=inc['date'],
            line_dash='dash',
            line_color=current['negative'],
            line_width=2,
            annotation_text=f"<b>{inc['type']}</b>",
            annotation_position='top left',
            annotation_font_size=12,
            annotation_font_color=current['negative']
        )
    
    bg_color = current['bg']
    text_color = current['text_primary']
    grid_color = current['border']
    
    fig.update_layout(
        height=400,
        margin=dict(l=60, r=40, t=40, b=60),
        hovermode='x unified',
        xaxis_title='Date',
        yaxis_title='Sentiment Score',
        showlegend=True,
        legend=dict(x=0, y=1),
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        xaxis=dict(gridcolor=grid_color, showgrid=True),
        yaxis=dict(gridcolor=grid_color, showgrid=True),
        font=dict(color=text_color, family='Inter, sans-serif')
    )
    
    return fig


@callback(
    Output('volume-chart', 'figure'),
    Input('theme-store', 'data'),
    prevent_initial_call=False
)
def update_volume_chart(theme):
    current = dark_theme if theme == 'dark' else light_theme
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=daily['date_day'],
        y=daily['review_count'],
        name='Reviews Per Day',
        marker=dict(color=current['accent'], opacity=0.7),
        hovertemplate='<b>%{x|%b %d}</b><br>Reviews: %{y}<extra></extra>'
    ))
    
    bg_color = current['bg']
    text_color = current['text_primary']
    grid_color = current['border']
    
    fig.update_layout(
        height=300,
        margin=dict(l=60, r=40, t=20, b=60),
        hovermode='x unified',
        xaxis_title='Date',
        yaxis_title='Number of Reviews',
        showlegend=False,
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        xaxis=dict(gridcolor=grid_color, showgrid=True),
        yaxis=dict(gridcolor=grid_color, showgrid=True),
        font=dict(color=text_color, family='Inter, sans-serif')
    )
    
    return fig


if __name__ == '__main__':
    print("\n" + "="*70)
    print("VoC Intelligence Dashboard")
    print("="*70)
    print("\nStarting server...")
    print("Open your browser: http://localhost:8050")
    print("Press CTRL+C to stop\n")
    
    app.run(debug=False, host='0.0.0.0', port=8050)
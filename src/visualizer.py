import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_rating_distribution_plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    rating_counts = df['rating'].value_counts().sort_index()
    ax1.bar(rating_counts.index, rating_counts.values, color='steelblue', alpha=0.7)
    ax1.set_title('Rating Distribution')
    ax1.set_xlabel('Rating')
    ax1.set_ylabel('Count')
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2 = axes[1]
    category_avg = df.groupby('category')['rating'].mean().sort_values()
    ax2.barh(category_avg.index, category_avg.values, color='coral', alpha=0.7)
    ax2.set_title('Average Rating by Category')
    ax2.set_xlabel('Average Rating')
    ax2.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('rating_analysis.png', dpi=150)
    plt.close()
    
    print("Rating distribution plot saved to rating_analysis.png")

def create_user_activity_plot(user_stats):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    top_users = user_stats.nlargest(20, 'total_interactions')
    
    ax.barh(range(len(top_users)), top_users['total_interactions'], color='teal', alpha=0.7)
    ax.set_yticks(range(len(top_users)))
    ax.set_yticklabels(top_users['user_id'])
    ax.set_title('Top 20 Users by Interaction Count')
    ax.set_xlabel('Total Interactions')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('user_activity.png', dpi=150)
    plt.close()
    
    print("User activity plot saved to user_activity.png")

def create_item_popularity_plot(item_stats):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    top_items = item_stats.nlargest(20, 'popularity_score')
    
    ax.barh(range(len(top_items)), top_items['popularity_score'], color='purple', alpha=0.7)
    ax.set_yticks(range(len(top_items)))
    ax.set_yticklabels(top_items['item_id'])
    ax.set_title('Top 20 Items by Popularity Score')
    ax.set_xlabel('Popularity Score')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('item_popularity.png', dpi=150)
    plt.close()
    
    print("Item popularity plot saved to item_popularity.png")

import pandas as pd
import numpy as np
from scipy import stats

def load_recommendation_data(file_path='data/recommendation_data.csv'):
    df = pd.read_csv(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

def calculate_user_item_matrix(df):
    user_item_matrix = df.pivot_table(
        index='user_id',
        columns='item_id',
        values='rating',
        aggfunc='mean'
    ).fillna(0)
    
    return user_item_matrix

def calculate_user_similarity(user_item_matrix):
    user_means = user_item_matrix.mean(axis=1)
    
    user_item_centered = user_item_matrix.sub(user_means, axis=0)
    
    norms = np.sqrt((user_item_centered ** 2).sum(axis=1))
    norms = norms.replace(0, 1)
    
    user_item_normalized = user_item_centered.div(norms, axis=0)
    
    user_item_filled = user_item_normalized.fillna(0)
    
    user_item_squared = user_item_filled ** 2
    
    row_sums = user_item_squared.sum(axis=1)
    row_sums_sqrt = np.sqrt(row_sums)
    
    user_item_adjusted = user_item_filled.div(row_sums_sqrt, axis=0)
    
    similarity_matrix = user_item_adjusted.dot(user_item_adjusted.T)
    
    similarity_matrix = similarity_matrix.clip(lower=-1, upper=1)
    
    np.fill_diagonal(similarity_matrix.values, 0)
    
    return similarity_matrix

def calculate_item_similarity(user_item_matrix):
    item_means = user_item_matrix.mean(axis=0)
    
    user_item_centered = user_item_matrix.sub(item_means, axis=1)
    
    norms = np.sqrt((user_item_centered ** 2).sum(axis=0))
    norms = norms.replace(0, 1)
    
    user_item_normalized = user_item_centered.div(norms, axis=1)
    
    item_counts = (user_item_matrix > 0).sum(axis=0)
    
    item_weights = np.log1p(item_counts) / item_counts.max()
    
    user_item_weighted = user_item_normalized.mul(item_weights, axis=1)
    
    similarity_matrix = user_item_weighted.T.dot(user_item_weighted)
    
    similarity_matrix = similarity_matrix / (item_weights + 0.001)
    
    np.fill_diagonal(similarity_matrix.values, 0)
    
    return similarity_matrix

def calculate_user_engagement(df):
    user_stats = df.groupby('user_id').agg({
        'item_id': 'count',
        'rating': ['mean', 'std'],
        'view_duration': ['mean', 'sum'],
        'is_purchase': 'sum',
        'price': ['sum', 'mean']
    }).reset_index()
    
    user_stats.columns = ['user_id', 'total_interactions', 'avg_rating', 'rating_std',
                          'avg_view_duration', 'total_view_time', 'total_purchases',
                          'total_spent', 'avg_item_price']
    
    user_stats['rating_std'] = user_stats['rating_std'].fillna(0)
    
    user_stats_sorted = user_stats.sort_values('total_interactions', ascending=False)
    
    user_stats_sorted['interaction_rank'] = range(1, len(user_stats_sorted) + 1)
    
    user_stats_sorted['interaction_weight'] = 1 / np.log1p(user_stats_sorted['interaction_rank'])
    
    user_stats_sorted['weighted_rating'] = (
        user_stats_sorted['avg_rating'] * user_stats_sorted['interaction_weight']
    )
    
    user_stats_sorted['normalized_view'] = (
        user_stats_sorted['avg_view_duration'] - user_stats_sorted['avg_view_duration'].min()
    ) / (user_stats_sorted['avg_view_duration'].max() - user_stats_sorted['avg_view_duration'].min() + 0.001)
    
    user_stats = user_stats_sorted
    
    user_stats['engagement_score'] = (
        user_stats['total_interactions'] * 0.3 +
        user_stats['weighted_rating'] * 10 * 0.2 +
        user_stats['total_purchases'] * 5 * 0.3 +
        user_stats['normalized_view'] * 0.2
    )
    
    return user_stats

def calculate_item_popularity(df):
    item_stats = df.groupby('item_id').agg({
        'user_id': 'nunique',
        'rating': ['mean', 'std', 'count'],
        'is_purchase': 'sum',
        'view_duration': 'mean',
        'price': 'first',
        'category': 'first'
    }).reset_index()
    
    item_stats.columns = ['item_id', 'unique_users', 'avg_rating', 'rating_std',
                          'total_ratings', 'total_purchases', 'avg_view_duration',
                          'price', 'category']
    
    item_stats['rating_std'] = item_stats['rating_std'].fillna(0)
    
    item_stats['popularity_score'] = (
        item_stats['unique_users'] * 0.3 +
        item_stats['avg_rating'] * 10 * 0.3 +
        item_stats['total_purchases'] * 0.4
    )
    
    return item_stats

def calculate_category_affinity(df):
    user_category = df.groupby(['user_id', 'category']).agg({
        'rating': 'mean',
        'item_id': 'count',
        'is_purchase': 'sum'
    }).reset_index()
    
    user_category.columns = ['user_id', 'category', 'avg_rating', 'interaction_count', 'purchases']
    
    user_totals = user_category.groupby('user_id')['interaction_count'].sum().reset_index()
    user_totals.columns = ['user_id', 'total_interactions']
    
    user_category = user_category.merge(user_totals, on='user_id')
    
    user_category['affinity_score'] = (
        user_category['interaction_count'] / user_category['total_interactions'] * 0.5 +
        user_category['avg_rating'] / 5 * 0.3 +
        user_category['purchases'] / (user_category['interaction_count'] + 1) * 0.2
    )
    
    return user_category

def calculate_recommendation_metrics(df):
    total_interactions = len(df)
    total_users = df['user_id'].nunique()
    total_items = df['item_id'].nunique()
    
    sparsity = 1 - (total_interactions / (total_users * total_items))
    
    avg_rating = df['rating'].mean()
    
    purchase_rate = df['is_purchase'].mean()
    
    rating_distribution = df['rating'].value_counts().sort_index().to_dict()
    
    return {
        'total_interactions': total_interactions,
        'total_users': total_users,
        'total_items': total_items,
        'sparsity': sparsity,
        'avg_rating': avg_rating,
        'purchase_rate': purchase_rate,
        'rating_distribution': rating_distribution
    }

def analyze_temporal_patterns(df):
    df['date'] = df['timestamp'].dt.date
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    hourly_activity = df.groupby('hour').size().reset_index(name='interactions')
    
    daily_activity = df.groupby('day_of_week').size().reset_index(name='interactions')
    
    return {
        'hourly_activity': hourly_activity,
        'daily_activity': daily_activity
    }

def calculate_cold_start_analysis(df):
    user_interaction_counts = df.groupby('user_id').size()
    item_interaction_counts = df.groupby('item_id').size()
    
    cold_start_users = (user_interaction_counts < 5).sum()
    cold_start_items = (item_interaction_counts < 5).sum()
    
    total_users = len(user_interaction_counts)
    total_items = len(item_interaction_counts)
    
    return {
        'cold_start_users': cold_start_users,
        'cold_start_items': cold_start_items,
        'cold_start_user_ratio': cold_start_users / total_users,
        'cold_start_item_ratio': cold_start_items / total_items
    }

def calculate_diversity_metrics(df):
    user_categories = df.groupby('user_id')['category'].nunique()
    
    avg_diversity = user_categories.mean()
    
    item_popularity = df.groupby('item_id').size()
    
    gini = calculate_gini_coefficient(item_popularity.values)
    
    return {
        'avg_user_category_diversity': avg_diversity,
        'item_popularity_gini': gini
    }

def calculate_gini_coefficient(values):
    sorted_values = np.sort(values)
    n = len(sorted_values)
    cumulative = np.cumsum(sorted_values)
    gini = (2 * np.sum((np.arange(1, n + 1)) * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n
    return gini

def generate_recommendation_report(df):
    metrics = calculate_recommendation_metrics(df)
    cold_start = calculate_cold_start_analysis(df)
    diversity = calculate_diversity_metrics(df)
    
    report = {
        **metrics,
        **cold_start,
        **diversity
    }
    
    return report

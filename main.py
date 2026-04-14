import pandas as pd
from src.analyzer import (
    load_recommendation_data,
    calculate_user_item_matrix,
    calculate_user_similarity,
    calculate_item_similarity,
    calculate_user_engagement,
    calculate_item_popularity,
    calculate_category_affinity,
    analyze_temporal_patterns,
    calculate_cold_start_analysis,
    calculate_diversity_metrics,
    generate_recommendation_report
)
from src.visualizer import (
    create_rating_distribution_plot,
    create_user_activity_plot,
    create_item_popularity_plot
)

def main():
    print("Loading recommendation data...")
    df = load_recommendation_data()
    
    print("Calculating user-item matrix...")
    user_item_matrix = calculate_user_item_matrix(df)
    print(f"Matrix shape: {user_item_matrix.shape}")
    
    print("\nCalculating user similarity...")
    user_similarity = calculate_user_similarity(user_item_matrix)
    print(f"User similarity matrix shape: {user_similarity.shape}")
    
    print("\nCalculating item similarity...")
    item_similarity = calculate_item_similarity(user_item_matrix)
    print(f"Item similarity matrix shape: {item_similarity.shape}")
    
    print("\nCalculating user engagement...")
    user_stats = calculate_user_engagement(df)
    print("\nUser Engagement (top 10):")
    print(user_stats.head(10))
    
    print("\nCalculating item popularity...")
    item_stats = calculate_item_popularity(df)
    print("\nItem Popularity (top 10):")
    print(item_stats.head(10))
    
    print("\nCalculating category affinity...")
    category_affinity = calculate_category_affinity(df)
    print("\nCategory Affinity (sample):")
    print(category_affinity.head(10))
    
    print("\nAnalyzing temporal patterns...")
    temporal = analyze_temporal_patterns(df)
    print("\nHourly Activity:")
    print(temporal['hourly_activity'])
    
    print("\nCalculating cold start analysis...")
    cold_start = calculate_cold_start_analysis(df)
    print(f"\nCold start users: {cold_start['cold_start_users']} ({cold_start['cold_start_user_ratio']:.2%})")
    print(f"Cold start items: {cold_start['cold_start_items']} ({cold_start['cold_start_item_ratio']:.2%})")
    
    print("\nCalculating diversity metrics...")
    diversity = calculate_diversity_metrics(df)
    print(f"\nAverage user category diversity: {diversity['avg_user_category_diversity']:.2f}")
    print(f"Item popularity Gini coefficient: {diversity['item_popularity_gini']:.4f}")
    
    print("\nGenerating recommendation report...")
    report = generate_recommendation_report(df)
    print("\nRecommendation Report:")
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")
    
    print("\nCreating visualizations...")
    create_rating_distribution_plot(df)
    create_user_activity_plot(user_stats)
    create_item_popularity_plot(item_stats)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()

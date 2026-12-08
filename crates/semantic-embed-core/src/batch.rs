//! Padding-aware batching for already tokenized inputs.

/// Groups input indices by descending length, preserving the original order of ties.
///
/// Each batch respects the item limit and the padded token budget (longest length times
/// batch size). An input longer than the budget forms its own batch. Every index appears
/// once, so a zero item limit is treated as one.
pub fn plan_batches(lengths: &[usize], max_items: usize, max_tokens: usize) -> Vec<Vec<usize>> {
    let max_items = max_items.max(1);
    let mut indices: Vec<_> = (0..lengths.len()).collect();
    indices.sort_by_key(|&index| std::cmp::Reverse(lengths[index]));

    let mut batches = Vec::new();
    let mut remaining = indices.as_slice();
    while let Some(&first) = remaining.first() {
        let longest = lengths[first];
        let token_capacity = max_tokens.checked_div(longest).unwrap_or(max_items);
        let batch_size = remaining.len().min(max_items).min(token_capacity.max(1));
        let (batch, rest) = remaining.split_at(batch_size);
        batches.push(batch.to_vec());
        remaining = rest;
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_cover_inputs_in_descending_order_within_budgets() {
        let cases: &[(&[usize], usize, usize)] = &[
            (&[], 3, 10),
            (&[0, 0, 0], 2, 0),
            (&[3, 2, 3, 2, 1, 3], 2, 100),
            (&[3, 1, 4, 4, 6, 12, 0, 1], 4, 12),
            (&[usize::MAX, usize::MAX, 1], 3, usize::MAX),
            (&[1, 0], 0, 0),
        ];
        for &(lengths, max_items, max_tokens) in cases {
            let batches = plan_batches(lengths, max_items, max_tokens);
            for batch in &batches {
                assert!(!batch.is_empty());
                assert!(batch.len() <= max_items.max(1));
                let longest = lengths[batch[0]];
                if longest > max_tokens {
                    assert_eq!(batch.len(), 1);
                } else {
                    assert!(longest.checked_mul(batch.len()).unwrap() <= max_tokens);
                }
            }

            let indices: Vec<_> = batches.into_iter().flatten().collect();
            assert!(indices.windows(2).all(|pair| {
                lengths[pair[0]] > lengths[pair[1]]
                    || (lengths[pair[0]] == lengths[pair[1]] && pair[0] < pair[1])
            }));
            let mut covered = indices;
            covered.sort_unstable();
            assert_eq!(covered, (0..lengths.len()).collect::<Vec<_>>());
        }
    }
}

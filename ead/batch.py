"""Small adapter from the framework's shared-prefix image builder to EAD inputs."""
import torch


def build_negative_batch(trainer, batch):
    from verl import DataProto

    if 'negative_bbox_images' not in batch.non_tensor_batch:
        raise ValueError('negative_bbox_images missing; run ead.scripts.prepare_data first')
    rows = []
    for i, images in enumerate(batch.non_tensor_batch['negative_bbox_images']):
        images = list(images) if images is not None else []
        if not trainer._teacher_images_available(images):
            raise ValueError(f'Masked image missing for batch row {i}')
        messages = trainer._prepare_teacher_messages(list(batch.non_tensor_batch['raw_prompt'][i]), images)
        rows.append(trainer._build_teacher_prompt_inputs(
            messages, batch.batch['responses'][i], batch.batch['response_mask'][i],
            max_prompt_len=trainer.config.actor_rollout_ref.actor.self_distillation.max_reprompt_len,
        ))
    device = batch.batch['responses'].device
    ids, masks, positions, starts, multimodal = zip(*rows, strict=True)
    padded_ids = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True,
                                                padding_value=trainer.tokenizer.pad_token_id or 0).to(device)
    padded_masks = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0).to(device)
    shape = (len(rows), *positions[0].shape[:-1], padded_ids.shape[-1])
    padded_positions = torch.zeros(shape, dtype=positions[0].dtype, device=device)
    for i, position in enumerate(positions):
        padded_positions[i, ..., :position.shape[-1]] = position.to(device)
        full_mm = batch.non_tensor_batch['multi_modal_inputs'][i]
        if not torch.equal(full_mm['image_grid_thw'].cpu(), multimodal[i]['image_grid_thw'].cpu()):
            raise ValueError('Full/masked visual patch grids differ')
    return DataProto.from_dict(tensors={
        'negative_input_ids': padded_ids, 'negative_attention_mask': padded_masks,
        'negative_position_ids': padded_positions, 'negative_response_start_idx': torch.stack(starts).to(device),
    }, non_tensors={'negative_multi_modal_inputs': list(multimodal)})

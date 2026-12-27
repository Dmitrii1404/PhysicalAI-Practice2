"""Build a shareable subset without checkpoints or machine-specific logs."""
import shutil
from pathlib import Path


def write_report(rows, test=False):
    folder = Path('report')
    folder.mkdir(exist_ok=True)
    text = [
        '**ТЕСТ. Не использовать для сдачи.**' if test else '',
        '# Практика 2. Перенос кубика манипулятором Panda',
        '',
        'Обучение PPO на CPU, физика MuJoCo (mj_step), модель и функции награды и наблюдений из PandaPickCube. '
        f'Число итераций в каждом опыте — {rows[0]["max_iters"]} по 40 шагов на среду, seed 1. '
        'Финальную политику проверяли на одинаковых десяти начальных состояниях с ключами 1–10. '
        'Успех означает, что в конце эпизода кубик оказался ближе 5 см к цели. '
        'Подъём фиксировался отдельно, если центр кубика оказался выше 20 см.',
        '',
        '| Опыт | Среды | box_target | robot_target_qpos | gripper_box | Награда | Δ награды | Время, мин | Δ времени, мин | SR | Δ SR, п. п. | Подъёмы | Ошибка, см |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        text.append(f"| {r['name']} | {r['num_envs']} | {r['box_target']} | {r['robot_target_qpos']} | "
                    f"{r['gripper_box']} | {r['mean_reward']:.2f} | {r['delta_mean_reward']:+.2f} | "
                    f"{r['seconds']/60:.1f} | {r['delta_seconds']/60:+.1f} | {r['SR']:.0%} | "
                    f"{r['delta_SR']*100:+.0f} | {r['grasps']}/10 | {r['mean_error_m']*100:.2f} |")
    text += ['', 'Изменения рассчитаны относительно baseline. Время включает компиляцию внутри цикла обучения.']
    if len(rows) == 5:
        base, scale, box, qpos, own = rows
        delta = max(abs(r['delta_SR']) for r in rows[1:4])
        leaders = ', '.join(r['name'] for r in rows[1:4] if abs(abs(r['delta_SR'])-delta)<1e-8)
        text += ['', '## Сравнение первых четырёх запусков', '',
                 f"При уменьшении числа сред вдвое бюджет сократился с {base['num_envs']*base['max_iters']*40} до {scale['num_envs']*scale['max_iters']*40} переходов. "
                 f"Изменение SR составило {scale['delta_SR']*100:+.0f} п. п., времени обучения {scale['delta_seconds']/60:+.1f} мин. "
                 f"При весе цели 40 перенос удался в {round(box['SR']*10)} эпизодах из 10, "
                 f"при весе исходной позы 30 — в {round(qpos['SR']*10)} из 10. "
                 + (f"Наибольшее изменение SR по модулю составило {delta*100:.0f} п. п. ({leaders}). " if delta else
                    "По SR все четыре опыта совпали. ")
                 + "SR выбран для сравнения потому, что критерий доставки одинаков для всех политик. "
                 "Взвешенная награда зависит от выбранных коэффициентов и может увеличиваться даже без успешного переноса.",
                 '', '## Нужна ли награда за приближение захвата?', '',
                 "До обучения ожидалось, что при отключении gripper_box уменьшатся число подъёмов и SR. "
                 "Без этой подсказки роботу труднее получить первый сигнал box_target, который включается после сближения с кубиком. "
                 f"При переходе от baseline к no_approach число подъёмов изменилось с {base['grasps']} до {own['grasps']}, "
                 f"а SR с {base['SR']:.0%} до {own['SR']:.0%}. "
                 + ("Оба показателя согласуются с прогнозом." if own['grasps']<base['grasps'] and own['SR']<base['SR']
                    else "Прогноз одновременного снижения обоих показателей не подтвердился.")
                 + " Один эпизод меняет оценку на 10 п. п. Для проверки устойчивости нужны повторные обучения с другими seed."]
    for r in rows:
        name = r['name']
        for suffix in ('reward.png', 'reward.csv', 'episodes.json', 'result.json'):
            shutil.copyfile(Path('logs')/name/suffix, folder/(name+'_'+suffix))
        text += ['', '## '+name, '', f'![Средняя награда за эпизод]({name}_reward.png)']
    shutil.copyfile('results.csv', folder/'results.csv')
    (folder/'README.md').write_text('\n'.join(text)+'\n',encoding='utf8')

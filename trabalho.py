import pulp


def main():
    # 1. DEFINIÇÃO DOS LOCAIS (NÓS) E PARÂMETROS DA ROTINA
    # Nó 1 representa Casa (ponto de partida e retorno obrigatório)
    locais = {
        1: "Casa",
        2: "Mercado",
        3: "Academia",
        4: "Farmácia",
        5: "Posto de Combustível",
        6: "Barbearia",
    }

    n = len(locais)
    nos = list(locais.keys())

    # Tempo médio de permanência em cada local (em minutos)
    tempo_permanencia = {
        1: 0,   # Casa (origem/retorno)
        2: 30,  # Mercado (~30 min)
        3: 50,  # Academia (~50 min)
        4: 15,  # Farmácia (~15 min)
        5: 10,  # Posto de Combustível (~10 min)
        6: 30,  # Barbearia (~30 min)
    }

    # Matriz de tempo estimado de deslocamento direto entre todos os pares (em minutos)
    tempo_deslocamento = {
        (1, 2): 8,  (1, 3): 12, (1, 4): 7,  (1, 5): 6,  (1, 6): 10,
        (2, 1): 8,  (2, 3): 10, (2, 4): 6,  (2, 5): 9,  (2, 6): 11,
        (3, 1): 12, (3, 2): 10, (3, 4): 8,  (3, 5): 9,  (3, 6): 12,
        (4, 1): 7,  (4, 2): 6,  (4, 3): 8,  (4, 5): 5,  (4, 6): 9,
        (5, 1): 6,  (5, 2): 9,  (5, 3): 9,  (5, 4): 5,  (5, 6): 10,
        (6, 1): 10, (6, 2): 11, (6, 3): 12, (6, 4): 9,  (6, 5): 10,
    }

    # Custo total de cada arco (i, j) = deslocamento(i, j) + permanência no destino j
    custo_arco = {
        (i, j): tempo_deslocamento[(i, j)] + tempo_permanencia[j]
        for (i, j) in tempo_deslocamento
    }

    # 2. CRIAÇÃO DO MODELO (PROBLEMA DO CAIXEIRO VIAJANTE)
    
    modelo = pulp.LpProblem("TSP_Rotina_Completa_Pessoal", pulp.LpMinimize)

    # Variáveis binárias x_{ij} = 1 se o trajeto direto de i para j for percorrido
    x = pulp.LpVariable.dicts(
        "x",
        custo_arco.keys(),
        lowBound=0,
        upBound=1,
        cat=pulp.LpBinary,
    )

    # Variáveis auxiliares u_i para ordem de visita (eliminação de sub-rotas MTZ)
    u = pulp.LpVariable.dicts(
        "u",
        [i for i in nos if i != 1],
        lowBound=1,
        upBound=n - 1,
        cat=pulp.LpContinuous,
    )

    # 3. FUNÇÃO OBJETIVO: MINIMIZAR O TEMPO TOTAL DA ROTINA COMPLETA

    modelo += (
        pulp.lpSum(custo_arco[arco] * x[arco] for arco in custo_arco),
        "Minimizar_Tempo_Total_Minutos",
    )

    # 4. RESTRIÇÕES DO MODELO
    # 4.1 Cada local deve ter exatamente 1 saída
    for i in nos:
        modelo += (
            pulp.lpSum(x[(i, j)] for j in nos if i != j) == 1,
            f"Saida_Unica_No_{i}",
        )

    # 4.2 Cada local deve ter exatamente 1 entrada
    for j in nos:
        modelo += (
            pulp.lpSum(x[(i, j)] for i in nos if i != j) == 1,
            f"Entrada_Unica_No_{j}",
        )

    # 4.3 Eliminação de sub-rotas
    for i in nos:
        for j in nos:
            if i != 1 and j != 1 and i != j:
                modelo += (
                    u[i] - u[j] + (n - 1) * x[(i, j)] <= n - 2,
                    f"Subrota_MTZ_{i}_{j}",
                )

    # 5. RESOLUÇÃO DO MODELO
    status = modelo.solve(pulp.PULP_CBC_CMD(msg=False))

    # 6. APRESENTAÇÃO DOS RESULTADOS
    print("=" * 72)
    print("OTIMIZAÇÃO DE ROTINA COMPLETA - PROBLEMA DO CAIXEIRO VIAJANTE (TSP)")
    print("=" * 72)
    print(f"Status da solução : {pulp.LpStatus[status]}")
    print(f"Tempo total mínimo: {pulp.value(modelo.objective):.0f} minutos")
    print("-" * 72)
    print("Sequência de trechos na rota ótima:")

    mapa_proximo = {}
    total_deslocamento = 0
    total_permanencia = 0

    for (i, j), var in x.items():
        val = pulp.value(var)
        if val is not None and round(val) == 1:
            mapa_proximo[i] = j

    # Reconstruir a ordem exata a partir de Casa (nó 1)
    rota = [1]
    atual = 1
    for _ in range(n):
        prox = mapa_proximo[atual]
        desl = tempo_deslocamento[(atual, prox)]
        perm = tempo_permanencia[prox]
        subtotal = custo_arco[(atual, prox)]
        total_deslocamento += desl
        total_permanencia += perm

        destino_label = "Casa (Retorno)" if prox == 1 else locais[prox]
        origem_label = "Casa (Saída)" if atual == 1 else locais[atual]

        print(
            f"  {len(rota)}. {origem_label} -> {destino_label} | "
            f"Deslocamento: {desl} min | Permanência: {perm} min | "
            f"Subtotal: {subtotal} min"
        )
        rota.append(prox)
        atual = prox

    print("-" * 72)
    print("Rota completa ótima:")
    nomes_rota = [
        "Casa" if no == 1 else locais[no]
        for no in rota
    ]
    print("  " + " -> ".join(nomes_rota))
    print("-" * 72)
    print(
        f"Resumo do tempo   : {total_deslocamento} min de deslocamento + "
        f"{total_permanencia} min de permanência = "
        f"{total_deslocamento + total_permanencia} min totais"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
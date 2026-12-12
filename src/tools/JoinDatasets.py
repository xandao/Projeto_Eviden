import pandas as pd
import argparse
import textwrap
import hashlib

class CustomFormatter(argparse.RawTextHelpFormatter):
  """
  Classe para fazer uma formatação customizada, derivada da classe
  argparse.RawTextHelpFormatter, que converte todos os "\n" 
  para quebras de linha nas ajudas do argparse. A derivação foi feita
  para permitir mudar o texto em ingles "usage:" para "uso:".

  """
  def _format_usage(self, usage, actions, groups, prefix):
    """
      Função para formatar a linha usage. Estamos substituindo a função
      da classe pai _format_usage para alterar o seu comportamento.

      Parâmetros:
        usage: Parâmetro passado a função _format_usage da classe pai 
          argparse.RawTextHelpFormatter, que é o usage passado ao 
          construtor argparse.ArgumentParser.     
        actions: Parâmetro passado a função _format_usage da classe pai
          argparse.RawTextHelpFormatter, que é uma lista com as opções
          definidas no parser usando o add_argument.     
        groups: Parâmetro passado a função _format_usage da classe pai
          argparse.RawTextHelpFormatter, e parece que tem as informações
          de divisão dos parâmetros e, grupos.     
        prefix: Parâmetro passado a função _format_usage da classe pai 
          argparse.RawTextHelpFormatter, com o prefixo "usage: " da
          ajuda, se for definido, que mudaremos para "uso: "
    """
    # Se nenhum prefixo for usado, o padrão do Python seria usar 
    # "usage: "". O código a seguir garante que será usado "uso:".
    if prefix is None:
        prefix = "uso: "
        
    # Chama o método original do argparse.RawTextHelpFormatter passando
    # o prefixo em português para continuar com a formatação da ajuda.
    return super()._format_usage(usage, actions, groups, prefix)  

def process_script_args():
  """
  Função para juntar as bases de dados de uma mesma aplicação em um
  único conjunto de dados, verificando se os arquivos existem e se podem
  ser lidos, se existem linhas duplicadas e salvando o conjunto de dados
  final em um arquivo CSV. 

  No momento, o utilitário possui somente dois parâmetros opcionais:
   
  -v, --verbose: Habilita a verbosidade com informações sobre o processo
    de concatenação dos conjuntos de dados das aplicações.
  -e coluna tabela com as informações adicionais, --extends coluna 
    tabela com as informações adicionais: Para cada valor da coluna 
    especificada, cria colunas adicionais no conjunto de dados final, 
    usando como referência os valores da coluna especificada e os 
    valores das colunas da tabela com as informações adicionais 
    referentes a esse valor da coluna especificada. A tabela com as
    informações adicionais deve ser um arquivo CSV, com a primeira linha
    contendo os nomes das colunas, e as demais linhas contendo os
    valores das colunas. A coluna especificada deve ser uma coluna da
    tabela com as informações adicionais, e os valores dessa coluna
    devem ser únicos na tabela com as informações adicionais. As colunas
    adicionais criadas no conjunto de dados final terão os nomes das 
    colunas da tabela com as informações adicionais.

  -h, --help: Mostra a ajuda com as opções do script de treinamento e
    com a sintaxe da linha de comando.

	Parâmetros:
    Não tem.

  Retorna:
    tuple: 
  """

  # Inicializa o analisador dos parâmetros do script de treinamento, com
  # uma descrição do que o script faz (parâmetro "description"), uma
  # descrição do formato da linha de comando do script (parâmetro
  # "usage"). Também informamos que vamos definir uma ajuda (help)
  # customizada, necessário para escrever a ajuda em português
  # (parâmetro "add_help" com o valor False), e uma classe de
  # formatação, necessária para lidar com múltiplas linhas e,
  # no nosso caso, que definimos um objeto da classe customizada 
  # CustomFormatter, mudar o nome na descrição da linha de comando do
  # inglês "usage:" para o português "uso" (parâmetro "formatter_class"
  # com a referência para a classe CustomFormatter customizada para
  # mostrar o "uso"). 
  parser = argparse.ArgumentParser(
    description="Script para treinar os modelos para todas as aplicações cujo "
                "uso será otimizado.", 
    usage="trainer [opções] Command [Parâmetros]",
    add_help=False, 
    formatter_class=CustomFormatter
  )

  # Cria um objeto cuja referência será armazenada em options para 
  # agrupar as opções gerais do script, sendo que a string 
  # "Opções principais" passada ao criar o objeto será o texto mostrado
  # antes dos textos com as descrições de cada opção do script, com 
  # exceção da ajuda, que será colocada em um outro grupo único.
  options = parser.add_argument_group("Opções principais")

  # Adiciona ao grupo de opções principais, referenciado por options, o
  # parâmetro command, que é obrigatório e define a lista de caminhos
  # com os arquivos de conjunto de dados. O parâmetro "type" com a
  # classe str define que o parâmetro usa strings, o parâmetro "nargs" 
  # com a string "*" indica que o parâmetro recebe zero ou mais strings
  # (devido ao "type" ser "str"), e o parâmetro "help" define uma
  # descrição para a opção. 
  options.add_argument(
    "dataset_files_path", 
    type=str, 
    nargs='*', 
    help=textwrap.dedent(
      """\
        Caminho para os arquivos de conjunto dados a serem unidos em um
        único conjunto de dados. 
      """
    )
  )

  # Adiciona ao grupo de opções principais, referenciado por options, o
  # parâmetro command, que é obrigatório e define a lista de caminhos
  # com os arquivos de conjunto de dados. O parâmetro "type" com a
  # classe str define que o parâmetro usa strings, o parâmetro "nargs" 
  # com a string "*" indica que o parâmetro recebe zero ou mais strings
  # (devido ao "type" ser "str"), e o parâmetro "help" define uma
  # descrição para a opção. 
  options.add_argument(
    "final_dataset_path", 
    type=str, 
    nargs=1, 
    help=textwrap.dedent(
      """\
        Caminho do arquivo como conjunto dados final, que será gerado a 
        partir da junção dos arquivos de conjunto de dados passados na
        linha de comando e da extensão, se a opção de extensão for 
        usada. O arquivo final será um arquivo no formato CSV.
      """
    )
  )

  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -v ou --verbose que habilita a verbosidade do script de treinamento,
  # mostrando diversas informações sobre o processo de treinamento dos
  # modelos e a escolha do melhor modelo para gerar os preditores.
  options.add_argument(
    "-v", "--verbose", 
    action="store_true", 
    default=False, 
    help="Habilita a verbosidade do script."
  )

  options.add_argument(
    "-e", "--extends",
    type=str,
    nargs=2,
    metavar=("coluna", "tabela"),
    help=textwrap.dedent(
      """\
        Para cada valor da coluna especificada, cria colunas adicionais no
        conjunto de dados final, usando como referência os valores da
        coluna especificada e os valores das colunas da tabela com as
        informações adicionais referentes a esse valor da coluna
        especificada. A tabela com as informações adicionais deve ser um
        arquivo CSV, com a primeira linha contendo os nomes das colunas,
        e as demais linhas contendo os valores das colunas. A coluna
        especificada deve ser uma coluna da tabela com as informações
        adicionais, e os valores dessa coluna devem ser únicos na tabela
        com as informações adicionais. 
      """
    )
  )

  # Cria um objeto cuja referência será armazenada em ajuda para criar 
  # um grupo somente com a opção de ajuda, sendo que a string  "Ajuda" 
  # passada ao criar o objeto será o texto mostrado antes do texto da 
  # opção de ajuda.
  ajuda = parser.add_argument_group("Ajuda")

  # Adiciona ao grupo de ajuda, referenciado por ajuda, a opção -h ou
  # --help que mostra a ajuda do script de otimização, com a descrição
  # da linha de comando e quais são as opções disponíveis e como elas
  # devem ser usadas. O parâmetro "action" com a string "help" define 
  # que a opção é uma opção de ajuda, e o parâmetro "help" define uma 
  # descrição para a opção.
  ajuda.add_argument(
    "-h", "--help", 
    action="help", 
    help="Mostra esta mensagem de ajuda e sai."
  )

  # Processa os parâmetros passados ao script de treinamento, que inclui
  # os possíveis comandos descritos anteriormente (applications, models 
  # e train) e os opções do script de treinamento, a opção de 
  # verbosidade e a opção de ajuda.
  args = parser.parse_args()

  # Define se a verbosidade está habilitada ou não, com base no valor do 
  # parâmetro verbose, cujo valor é True se a opção -v ou --verbose foi 
  # passada na linha de comando, e False caso contrário. 
  verbose = args.verbose

  # Define o comando a ser executado, que é uma lista de strings, sendo 
  # a primeira string o comando a ser executado (applications, models ou
  # train) e as demais strings, se existirem, os parâmetros do comando.
  dataset_files_path = args.dataset_files_path
  final_dataset_path = args.final_dataset_path
  if args.extends: # args.extends -> None
    extends_column, extends_table = args.extends
  else:
    extends_column = None
    extends_table = None

  # Retorna uma tupla com três elementos, sendo o primeiro a lista com o
  # comando a ser executado e seus parâmetros, e o segundo um booleano
  # indicando se a verbosidade está habilitada.
  return (dataset_files_path, final_dataset_path, extends_column, 
          extends_table, verbose)

def read_training_data(dataset_files, final_dataset_file, extends_column, 
                       extends_table, 
                       verbose=False):
  """
  Função para ler os dados de treinamento de uma aplicação, usando as
  informações da aplicação e do sistema.

  Parâmetros:
    dataset_files (list): Lista com os nomes dos arquivos com os 
                          conjuntos de dados a serem lidos e
                          concatenados.                          
    extends_column (str): Nome da coluna que será usada para estender os dados.
    extends_table (str): Nome da tabela que contém os dados a serem estendidos.
    verbose (bool): Indica se a verbosidade está habilitada, ou seja, se
                    deverão ser impressas as mensagens de log.

  Retorna:
    DataFrame | None: Se nenhum erro ocorreu, os conjuntos de dados da 
                      aplicação, para a qual estamos gerando o preditor, 
                      lidos e concatenados em um único conjunto de
                      dados, ou None caso algum erro ocorra durante a 
                      leitura dos arquivos de dados.
  """  

  try:
    # Inicializa um DataFrame vazio que será usado para armazenar as
    # colunas relevantes (passadas em used_columns) dos arquivos com os 
    # conjuntos de dados das aplicações.
    dataset = pd.DataFrame()

    # Percorre todos os arquivos com os conjuntos de dados das
    # aplicações, que são passados na lista dataset_files.
    for file_name in dataset_files:
      # Lê o arquivo com o conjunto de dados da aplicação, usando
      # somente as colunas relevantes passadas em used_columns, e
      # armazena o resultado em um DataFrame temporário.
      file_dataset = pd.read_csv(file_name)
      
      # Concatena o DataFrame temporário com o DataFrame principal, que
      # irá armazenar todos os conjuntos de dados das aplicações, lidos
      # e concatenados em um único conjunto de dados.
      dataset = pd.concat([dataset, file_dataset])  

    # Como os índices dos DataFrames lidos podem ser diferentes, e como
    # o concatenarmos os DataFrames, os índices podem ficar desordenados
    # e podem haver índices duplicados, então redefinimos os índices do
    # DataFrame principal.
    dataset = dataset.reset_index(drop=True)		

    # Verifica se existem linhas duplicadas no DataFrame principal, e 
    # se existirem, imprime uma mensagem de aviso informando a
    # quantidade de linhas duplicadas encontradas e que estão sendo 
    # removidas do DataFrame principal.
    num_duplicates = dataset.duplicated().sum()
    if num_duplicates > 0:
      print(f"⚠️ Foram encontradas {num_duplicates} linhas duplicadas "
            "no conjunto de dados, que serão removidas.") 
      print("⚠️ Linhas duplicadas no conjunto de dados final:")
      print("\n", dataset[
        dataset.duplicated(keep=False)
      ].to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", sep="")

      # Remove as linhas duplicadas do DataFrame principal. 
      dataset = dataset.drop_duplicates() 

    # Determina quais colunas do conjunto de dados tem valores Nan, pois
    # elas serão descartadas.
    colunas_com_nan = dataset.columns[dataset.isna().any()].tolist()

    # Verifica se existem colunas com valores NaN no conjunto de dados 
    # final.
    if colunas_com_nan: 
      # Como existem colunas com valores NaN no conjunto de dados final, 
      # então imprimimos uma mensagem de aviso informando quais são 
      # essas colunas.
      print(f"⚠️ A(s) coluna(s) {','.join(colunas_com_nan)} possuem valores "
             "NaN no conjunto de dados final e será(rão) descartada(s).")

      # Depois de imprimir a mensagem de aviso, descartamos as colunas 
      # com valores NaN do conjunto de dados final, usando o método 
      # dropna do Pandas.
      dataset = dataset.dropna(axis=1, how='any')

    # Se a verbosidade está habilitada, imprimimos o conjunto de dados
    # original da aplicação e os dados estatísticos referentes a esse
    # conjunto de dados.
    if verbose:
      # Imprime o conjunto de dados original da aplicação final, já com
      # todos os conjuntos de dados concatenados.
      print(f"➡️ Conjunto de dados original da aplicação ({len(dataset)} no "
            "total)")
      print("\n", dataset.to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", 
            sep="")

      # Imprime os dados estatísticos referentes a esse conjunto de
      # dados.
      print("➖➡️ Dados estatísticos referentes ao conjunto de dados "
            "original:")
      print("\n", dataset.describe().to_markdown(tablefmt="grid", 
                                                 floatfmt=".2f"), "\n", sep="")
      
      # Gera um hash exato dos do conjunto de dados, para verificar se
      # existem alterações quando o treinamento é feito em máquinas
      # diferentes.
      dataset_hash = hashlib.md5(
        pd.util.hash_pandas_object(dataset,  index=True).values.tobytes()
      ).hexdigest()

      # Imprime a hash do conjunto de dados original.
      print(f"➡️ Hash do conjunto de dados original: {dataset_hash}")

    # Estende a tabela com as informações adicionais, se a opção de 
    # extensão foi passada na linha de comando, ou seja ,se 
    # extends_column e extends_table não são None. A extensão é feita 
    # usando a função merge do pandas, que faz um
    if extends_column is not None and extends_table is not None:
      # Primeiramente precisamos ler a tabela com as informações 
      # adicionais, que é um arquivo CSV, e armazenar o resultado em um 
      # DataFrame temporário.
      extends_df = pd.read_csv(extends_table)
      # Se a verbosidade está habilitada, imprimimos a tabela com as 
      # informações adicionais, que será usada para estender o conjunto 
      # de dados final.
      if verbose:
        # Imprime o conjunto de dados original da aplicação final, já com
        # todos os conjuntos de dados concatenados.
        print("➖➡️ Tabela com os dados a serem adicionados no conjunto de "
              "dados final:")
        print("\n", extends_df.to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", 
              sep="")

      # Fazemos a junção do DataFrame principal com o DataFrame temporário
      # usando a função merge do pandas, que faz um join entre os dois
      # DataFrames, usando a coluna especificada em extends_column como
      # chave para a junção. O resultado é armazenado no DataFrame
      # principal, que agora contém as colunas adicionais da tabela com
      # as informações adicionais.
      dataset = pd.merge(dataset, extends_df, on=extends_column, how='left')

    # Se a verbosidade está habilitada, imprimimos o conjunto de dados
    # original da aplicação e os dados estatísticos referentes a esse
    # conjunto de dados.
    if verbose:
      # Imprime o conjunto de dados original da aplicação final, já com
      # todos os conjuntos de dados concatenados.
      print(f"➡️ Conjunto de dados final da aplicação com as extensões ("
            f"{len(dataset)} no total)")
      print("\n", dataset.to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", 
            sep="")

      # Imprime os dados estatísticos referentes a esse conjunto de
      # dados.
      print("➖➡️ Dados estatísticos referentes ao conjunto de dados "
            "final:")
      print("\n", dataset.describe().to_markdown(tablefmt="grid", 
                                                 floatfmt=".2f"), "\n", sep="")
      
      # Gera um hash exato dos do conjunto de dados, para verificar se
      # existem alterações quando o treinamento é feito em máquinas
      # diferentes.
      dataset_hash = hashlib.md5(
        pd.util.hash_pandas_object(dataset,  index=True).values.tobytes()
      ).hexdigest()

      # Imprime a hash do conjunto de dados final.
      print(f"➡️ Hash do conjunto de dados final: {dataset_hash}")

    # Salva o conjunto de dados final em um arquivo CSV, cujo nome é
    # passado na linha de comando, e que será usado para treinar os
    # modelos de predição.
    dataset.to_csv(final_dataset_file, index=False) 
 
    # Como conseguimos ler o(s) conjunto(s) de dados, então retornamos o
    # DataFrame com esse(s) conjunto(s).
    return True

  # O arquivo não foi encontrado.
  except FileNotFoundError as e:
    print(f"❌ O arquivo {file_name} não foi encontrado!")
  
    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False

  # O caminho é para um diretório e não um arquivo.
  except IsADirectoryError as e:
    print(f"❌ O caminho {file_name} é um diretório!")
  
    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False

  # O arquivo não pôde ser aberto devido a problemas de permissão.
  except PermissionError as e:
    print(f"❌ Erro de permissão ao acessar o arquivo {file_name}!")

    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 

    # lidos com sucesso.
    return False

  # Ocorreu um erro de I/O ao acessar o arquivo.
  except IOError as e:
    print(f"❌ Erro de I/O ao acessar o arquivo {file_name}!")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")

    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False

  # Ocorreu um erro de codificação dos caracteres do arquivo, por 
  # exemplo, o arquivo está no formato Latin-1 ao invés do UTF-8.
  except UnicodeDecodeError as e:
    print("❌ Erro de codificação ao acessar o arquivo "
          f"{file_name}!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print(f"❌ Mensagem de erro: {str(e)}!")

    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False

  # Algumas das colunas especificadas em used_columns não existem no
  # arquivo.
  except ValueError as e:
    print(f"❌ Erro ao processar os dados do arquivo {file_name}, "
          "um valor errado foi usado!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print(f"❌ Mensagem de erro: {str(e)}!")

    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False

  # Uma chave não existe
  except KeyError as e:
    print(f"❌ Fou usada uma ma chave não existe em um DataFrame!")
    print(f"❌ Mensagem de erro: {str(e)}!")

    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False


  # Ocorreu alguma outra exceção inesperada.
  except Exception as e:
    print(f"❌ Erro desconhecido ao acessar o arquivo {file_name}!")
    print(f"❌ Mensagem de erro: {str(e)}!")

    # Retorna False porque o(s) conjunto(s) de dados não foi(foram) 
    # lidos com sucesso.
    return False

# Processa a linha de comando do script de junção das bases de dados.
(
  dataset_files_path, 
  final_dataset_path, 
  extends_column, 
  extends_table, 
  verbose
) = process_script_args()

# Gera o novo conjunto de dados, lendo os arquivos com os conjuntos de
# dados de uma  aplicação, concatenando-os em um único conjunto de 
# dados e estendendo o conjunto de dados com as informações adicionais, 
# se a opção de extensão foi passada na linha de comando.
final_dataset = read_training_data(
  dataset_files_path, 
  final_dataset_path[0], 
  extends_column, 
  extends_table, 
  verbose=verbose
) 
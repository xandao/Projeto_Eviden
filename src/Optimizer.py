# Bibliotecas do Python usadas pelo código do script de otimização.
import pandas as pd
import numpy as np
from Utils.Suggestions import SuggestionsPredictor
from Utils.ReadConfigs import (
    ReadApplicationsConfigs,
    PredictorsInfoConfig,
    ReadSystemConfig,
    ReadUserConfig,
)
import sys
import argparse
from pathlib import Path
import os
from functools import partial
import subprocess
from Utils.Common import (
  BASE_FILES_PATH_ENV_NAME, 
  BASE_FILES_PATH, 
  CONFIGS_FILES_DIR, 
  DEBUG_CODE, 
  CustomFormatter
)
import textwrap
import tempfile
import re
from importlib import import_module

def read_configs(verbose=False):
  """
  Lê os arquivos de configuração do sistema, das aplicações e do
  usuário. Retorna uma tupla com os seguintes elementos, referentes às
  configurações lidas:

  - configs_file_path: Caminho para o diretório de configuração.
  - system_config: Dicionário com as configurações do sistema.
  - applications_configs: Dicionário com as configurações das 
    aplicações.
  - user_config: Dicionário com as configurações do script de otimização
                 usado pelo usuário.
  - predictors_info_config: Dicionário com as informações dos 
                            preditores.

  Se algum dos arquivos de configuração não puder ser lido, a função
  retorna None para todos os elementos da tupla.

  Parâmetros:
    verbose (bool): Se True, imprime mensagens detalhadas durante a 
                    leitura dos arquivos de configuração.

  Retorna:
    tuple: Uma tupla com os elementos configs_file_path, system_config, 
           applications_configs, user_config, predictors_info_config
  """

  # Primeiramente verifica se a variável de ambiente com o caminho da 
  # base do diretório com os arquivos dos scripts está definida,
  # o que ocorrerá somente se a variável de ambiente 
  # SCRIPTS_BASE_FILES_PATH estiver definida ao executar o script
  # de otimização. 
  if BASE_FILES_PATH is None:
    # Se a varável de ambiente não estiver definida, imprime uma
    # mensagem de erro com o nome da variável de ambiente.
    print(f"❌ Variável de ambiente {BASE_FILES_PATH_ENV_NAME} com o caminho "
          "da base dos scripts não foi definida")

    # Como não temos como ler os arquivos de configuração pois não
    # sabemos o diretório com as configurações, retorna None para todos
    # os elementos da tupla.
    return None, None, None, None, None
  else:
    # Como o diretório base dos arquivos dos scripts está definido,
    # descobrimos o caminho do diretório com os arquivos de
    # configuração, que será composto por este diretório base e o
    # subdiretório definido na variável CONFIGS_FILES_DIR (este nome de
    # subdiretório é definido pela variável de ambiente 
    # SCRIPTS_CONFIGS_DIR, que pode ser definida pelo administrador
    # do sistema para mudar o valor default "configs" usado quando a
    # variável não for definida.
    configs_file_path = BASE_FILES_PATH / CONFIGS_FILES_DIR

  # Lê as configurações do sistema, que são usadas para ler as
  # configurações das aplicações, pois é neste arquivo que está o nome
  # do diretório com as configurações das aplicações. O caminho do
  # arquivo de configuração do sistema é composto pelo diretório de 
  # configuração e o nome do arquivo de configuração do sistema, que é 
  # definido como "system_config.json". O nome está atualmente fixo no
  # código, mas podemos no futuro permitir que seja definido por uma
  # variável de ambiente.
  system_config_file_path = configs_file_path / 'system_config.json'

  # Lê as configurações do sistema usando a classe ReadSystemConfig, 
  # usando a função read_system_config, para ler o arquivo de
  # configuração do sistema e retorna um dicionário com as configurações
  # lidas. Se o arquivo não puder ser lido, a função retorna None.
  system_config = ReadSystemConfig(verbose).read_system_config(
    system_config_file_path)

  # Verifica se as configurações do sistema foram lidas com sucesso, 
  # pois são necessárias para ler os arquivos de configuração das
  # aplicações, já que o nome do diretório com os arquivos de
  # configuração das aplicações está definido no arquivo de configuração
  # do sistema.
  if system_config is None:
    # Se não foi possível ler as configurações do sistema, não podemos
    # ler as configurações das aplicações, porque não sabemos o nome do
    # diretório com as configurações das aplicações, dentro do diretório
    # de configuração. Neste caso, definimos applications_configs como
    # None, para indicar que não foi possível ler as configurações das
    # aplicações.
    applications_configs = None
  else:    
    # Para ler as configurações das aplicações, precisamos do caminho do
    # diretório com os arquivos de configuração das aplicações, que é
    # composto pelo diretório de configuração e o subdiretório definido
    # na chave "applications_path" do dicionário system_config definido
    # pelo arquivo de configuração do sistema. 
    applications_configs_dir_path = (
        configs_file_path / system_config["applications_path"]
    )

    # Lê as configurações das aplicações usando a classe
    # ReadApplicationsConfigs, para processar, usando a função 
    # read_applications_config desta classe, o diretório de configuração
    # das aplicações e retorna um dicionário com as configurações lidas, 
    # caso o diretório possa ler lido, tenha os arquivos de configuração 
    # das aplicações e estes possam ser lidos sem erros. Se algum erro
    # ocorrer durante o processamento do diretório ou dos arquivos de
    # configuração das aplicações, a função retorna None.
    applications_configs = ReadApplicationsConfigs(
      verbose
      ).read_applications_config(applications_configs_dir_path)

  # Define o caminho do arquivo de configuração do script de otimização,
  # usado pelos usuários, que é composto pelo diretório de configuração
  # e o nome do arquivo de configuração do script de otimização, que é
  # definido como "user_config.json". O nome está atualmente fixo no 
  # código, mas podemos no futuro permitir que seja definido por uma
  # variável de ambiente ou no arquivo de configuração do sistema.
  user_config_file_path = configs_file_path / 'user_config.json'

  # Lê as configurações do script de otimização, usando a classe
  # ReadUserConfig, que lê o arquivo de configuração do usuário
  # como o nome do script de submissão default gerado se o usuário não
  # especificar um nome para o script e outras configurações do script,
  # como o nome do programa de submissão do script (default para sbatch)
  # e a expressão regular para extrair o ID do trabalho submetido da
  # saída do programa de submissão. 
  # TODO: Existem algumas configurações do script de otimização que
  # ainda não foram usadas, como as dadas na chave 
  # 'collect_consumed_energy' para coletar o consumo de energia do job
  # submetido,  que ainda não foi implementado (seria similar ao que
  # fizemos ao obter o consumo de energia nas execuções do RAxML e dos
  # benchmarks do NAS) e a chave 'users_activity', um dicionario com as
  # informações para coletar os dados da melhor sugestão de configuração
  # e os parâmetros da aplicação, o tempo de execução estimado e as 
  # informações sobre o trabalho, ou seja, o seu nome e o JobID, e 
  # salva-los em um arquivo CSV, sendo que um arquivo será gerado para
  # cada aplicação das que podem ser otimizadas.
  user_config = ReadUserConfig(verbose).read_user_config(
    user_config_file_path)

  # Verifica se as configurações do sistema foram lidas com sucesso, 
  # pois o nome do diretório com os preditores e o nome do arquivo de
  # configuração dos preditores estão definidos no arquivo de
  # configuração do sistema.
  if system_config is None:
    # Se não foi possível ler as configurações do sistema, não podemos
    # ler o arquivo com os nomes dos arquivos dos preditores, pois não
    # temos o diretório dos preditores nem o nome do arquivo de 
    # configuração dos preditores, portanto definimos
    # predictors_info_config como None, para indicar que não foi
    # possível ler as informações dos preditores.
    predictors_info_config = None
  else:
    # Define o caminho do arquivo de configuração com as informações dos
    # preditores, que é composto pelo diretório de configuração, o
    # subdiretório definido na chave "predictors_path" do dicionário
    # system_config e o nome do arquivo de configuração dos preditores
    # definido na chave "predictors_info_config_filename" do dicionário
    # system_config.
    predictors_info_file_path = (
        BASE_FILES_PATH
        / Path(system_config["predictors_path"])
        / system_config["predictors_info_config_filename"]
    )

    # Lẽ o dicionário com as informações dos preditores, que é usado 
    # para ler os preditores usados para fazer a sugestão da melhor
    # configuração de execução das aplicações. Cada aplicação tem um
    # preditor, com a chave do dicionário igual ao nome da aplicação, e 
    # o valor sendo o nome do arquivo que armazena o preditor no 
    # diretório de preditores. O caminho do arquivo de configuração com
    # as informações dos preditores é composto pelo diretório de
    # configuração, o subdiretório definido na chave "predictors_path"
    # do dicionário system_config e o nome do arquivo de configuração
    # dos preditores definido na chave "predictors_info_config_filename"
    # do dicionário system_config. 
    predictors_info_config = PredictorsInfoConfig(
      verbose
    ).read_predictors_info_config(
      predictors_info_file_path
    )

  # Retorna uma tupla com cinco elementos, sendo o primeiro o caminho do
  # diretório de configuração, o segundo o dicionário com as
  # configurações do sistema, o terceiro o dicionário com as 
  # configurações das aplicações, o quarto o dicionário com as
  # configurações do script de otimização e o quinto o dicionário com as
  # informações dos preditores. Se algum dos arquivos de configuração 
  # não pode ser lido, a função retorna None para o arquivo que não foi
  # lido.
  return (configs_file_path, system_config, applications_configs, user_config,
          predictors_info_config)

def find_application_config(applications_config, application_name):
  """
  Função para procurar e retornar a chave referenciando as configurações
  de uma aplicação identificada pelo seu executável, que pode ser um dos
  nomes de executáveis dados na lista referenciada pela chave 
  'executable_names' do dicionário referenciado pela chave 'user' do 
  dicionário com as configurações de uma aplicação. Será escolhida a
  primeira aplicação para a qual o nome do executável está na sua lista
  de executáveis logo, para evitar inconsistências, duas aplicações 
  diferentes, mesmo que sejam variações da mesma aplicação, por exemplo,
  compiladas para usar somente MPI ou MPI com OpenMP, não podem ter o 
  mesmo nome para o executável.

  Parâmetros:
    applications_config (dict): Dicionário com todas as configurações
                                das aplicações que podem ser otimizadas
                                pelo script de otimização, sendo que
                                cada chave, associada e identificando
                                uma aplicação, tem uma referência para o
                                dicionário com as configurações dessa
                                aplicação.
    application_name (str): Nome de um dos possíveis arquivos
                            executáveis da aplicação, passados pelo
                            usuário como o primeiro parâmetro da
                            aplicação, que identifica a aplicação que o
                            usuário está tentando otimizar (o parâmetro
                            que vem logo após do separador '--'). 

  Retorna:
    str | None: String com o nome que identifica a aplicação, ou seja, a
                chave no dicionário applications_config com a referência
                para o dicionário com as configurações da aplicação que 
                possui como possíveis nomes de executáveis o nome dado
                em application_name. Se application_name não for achado
                em nenhum dos nomes de executáveis, considerando cada
                aplicação definida pelas chaves do dicionário
                applications_config, então será retornado None para
                indicar que esta aplicação não é ainda suportada e
                portanto não pode ser otimizada.
  """

  # Inicializa a variável que armazenará a chave da aplicação no
  # dicionário applications_config com None, inicialmente indicando que
  # a aplicação cujo executável é passado em application_name não é
  # suportada.
  application_id = None

  # Para verificar se application_name é um possível nome de executável
  # de uma das aplicações suportadas, precisamos percorrer todas as
  # chaves do dicionário applications_config.
  for application_id_aux in applications_config.keys():
    # Verifica se application_name é um dos executáveis da aplicação
    # para a qual estamos verificando os seus possíveis executáveis,
    # identificada pela chave application_id_aux. Para fazer isso, basta
    # verificar se a string application_name está dentro (é uma das
    # strings, usando o operador in) da lista definida pela chave
    # 'executable_names' do dicionário referenciado pela chave 'user',
    # com todos os possíveis nomes dos executáveis para a aplicação
    # identificada por application_id_aux.
    if application_name in (
      applications_config[application_id_aux]['user']['executable_names']
    ):
      # Se o application_name for um dos nomes dos executáveis, então
      # encontramos a chave no dicionário applications_config, ou seja,
      # a string application_id_aux. Logo, definimos application_id, com
      # a chave da aplicação para a referência application_id_aux, com o
      # nome da chave da aplicação, e encerramos a verificação, pois já
      # encontramos a chave identificando a aplicação a ser otimizada.
      application_id = application_id_aux
      break

  # Retorna a variável application_id, que terá a chave do dicionário
  # applications_config com a referência da configuração da aplicação a
  # ter a sua execução otimizada se application_name for um dos
  # possíveis executáveis de uma das aplicações ou None em caso
  # contrário, para indicar que a aplicação não pode ter a sua execução
  # otimizada.
  return application_id

def process_args(applications_config):
  """
  Função para processar a linha de comando do script de otimização. A 
  linha de comando é dividida em duas partes, de acordo com o separador
  '--', a parte antes do separador, os parâmetros do script de
  otimização, e os parâmetros após o separador, o nome da aplicação 
  seguido pelos parâmetros da aplicação. Os parâmetros do script, da
  aplicação e o nome são todos separados por espaços. No momento, temos
  somente os seguintes parâmetros:
  # TODO: Eu estou pensando, no caso dos parâmetros relacionados as
  # variáveis de configuração, mostrar somente as variáveis usadas pela
  # aplicação que está sendo otimizada. Isso necessitaria mudar o código
  # para detectar a aplicação nesta função. Eu acho adequado, porque
  # além de poder fazer isso, poderíamos concentrar todo o código de
  # processamento dos parâmetros, incluindo o da aplicação, nesta
  # função, além de já fazer o tratamento dos parâmetros -n, -p e -t e
  # os outros que serão similares.

  -r, --run: Submete o script com a melhor configuração de execução.
  -j, --jobname: Nome do trabalho registrado no sistema de submissão.
  -s, --script: Salva o script gerado em um arquivo.
  -S, --suggestion: Mostra somente a sugestão para os parâmetros do
                    script.
  -n, --nodes: Lista com os possíveis números de nós, se a aplicação usa
               múltiplos nós. Usada conjuntamente com as opções, quando
               aplicáveis, -p, -t e -g.
  -p, --process: Lista com os possíveis números de processos, se a 
                 aplicação usa múltiplos processos por nó. Usada
                 conjuntamente com as opções, quando aplicáveis, -n ,-t
                 e -g. 
  -t, --threads: Lista com os possíveis números de threads, se a 
                 aplicação usa múltiplas threads por nó. Usada 
                 conjuntamente com as opções, quando aplicáveis, -n, -p
                 e -g. 
  -g, --gpus: Lista com os possíveis números de gpus, se a aplicação usa
              múltiplas GPUs por nó. Usada conjuntamente com as opções, 
              quando aplicáveis, -n, -p e -t. 
  -l, --list: Lista as aplicações cujas execuções podem ser otimizadas 
              pelo script.
  -v, --verbose: Habilita a verbosidade com informações sobre a melhor
                 sugestão de configuração escolhida para a aplicação.
  -h, --help: Mostra a ajuda com as opções do script de otimização e com
              a sintaxe da linha de comando.

	Parâmetros:
    applications_config (dict): Dicionário com todas as configurações
                                das aplicações que podem ser otimizadas
                                pelo script de otimização, sendo que
                                cada chave, associada e identificando
                                uma aplicação, tem uma referência para o
                                dicionário com as configurações dessa
                                aplicação.

  Retorna:
    tupla: Uma tupla com três elementos, o primeiro é as informações
           sobre os parâmetros do script de otimização descritos 
           anteriormente em um objeto da classe NameSpace, e o segundo
           parâmetro retorna os parâmetros da aplicação em uma lista, e 
           o terceiro parâmetro retorna o identificador da aplicação, se
           o nome passado pelo usuário é um executável válido de uma
           aplicação ou None em caso contrário.
  """

  # Define a string "--" usada para definir, nos parâmetros passados ao
  # script quando o usuário executou ele no terminal, o ponto em que
  # temos os parâmetros do script nos parâmetros do primeiro até o
  # parâmetro igual à string, e o que vem depois deste parâmetro, o 
  # nome da aplicação seguido pelos parâmetros da aplicação. 
  # TODO: Defini o valor fixo "--"" porque é o usado na maior parte dos
  # programas e scrips para separar os parâmetros do script dos da 
  # aplicação que o script trata,
  application_param_separator = '--'

  # Verifica a string application_param_separator que define o separador
  # está na lista de argumentos passados ao script e dados na lista
  # sys.argv.
  if application_param_separator in sys.argv:
    # Como o separador está na lista, primeiramente descobrimos a sua
    # posição separator_pos na lista,
    separator_pos = sys.argv.index(application_param_separator)

    # Como as listas do Python são indexadas a partir da posição 0, e
    # como o primeiro parâmetro da lista sys.argv sempre será, como em
    # outros comandos de terminal do Linux e suas variantes, o nome do
    # script de otimização, então os parâmetros do script de otimização
    # estarão na posição de 1 até separator_pos - 1. A lista com esses
    # parâmetros será armazenada em script_args.
    script_args = sys.argv[1:separator_pos]

    # Verifica se temos pelo menos o nome da aplicação, ou seja, se:
    # separator_pos = len(sys.argv) - 1 (sem nada depois do "--")
    # separator_pos = len(sys.argv) - 2 (somente nome da aplicação)
    # separator_pos < len(sys.argv) - 2 (nome da aplicação e pelo menos
    # um parâmetro.
    if separator_pos < len(sys.argv) - 1:
      # O nome da aplicação e os parâmetros da aplicação estarão na
      # posição de separator_pos + 1 até o final da lista. A lista com
      # o nome da aplicação e os seus parâmetros será armazenada em 
      # application_args. Note que a sintaxe do script de otimização 
      # exige que o primeiro elemento dessa lista seja o nome da
      # aplicação. 
      application_args = sys.argv[separator_pos+1:]

      # Como temos um nome da aplicação e pelo menos um parâmetro da
      # aplicação, define o nome da aplicação passado pelo usuário na 
      # linha de comando.
      application_name = application_args[0]
    else:
      # Neste caso, não temos o nome da aplicação, então definimos a
      # variável application_name como None, para indicar que não vamos
      # otimizar uma aplicação, assim como application_id, e
      # application_args também como None, porque nenhum parâmetro foi
      # passado depois do separador '--'
      application_name = None
      application_id = None   
      application_args = None

      # Como temos o separador '--', devemos removê-lo dos parâmetros do
      # script de otimização.
      script_args = sys.argv[1:separator_pos]
  else:
    # Se o separador não estiver na lista, então todos os parâmetros
    # serão atribuídos a lista de parâmetros do script de otimização.
    script_args = sys.argv[1:]

    # Como não foi usado o separador, então não foi passado o nome da
    # aplicação e nem a lista de argumentos, logo deveremos definir as
    # variáveis application_name com o nome do executável da aplicação,
    # application_id com o nome interno da aplicação, e application_args
    # com os parâmetros da aplicação como None. 
    application_name = None
    application_id = None   
    application_args = None

  # Inicializa o analisador dos parâmetros do script de otimização, com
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
    description="Script para escolher a melhor configuração para as "
                "aplicações selecionadas.",
    usage="script_optimizer [opções] -- [executável da aplicação] [-h] ["
          "opções obrigatórias da aplicação] [outras opções da aplicação]",
    add_help=False,
    formatter_class=CustomFormatter
  )

  # Cria um objeto cuja referência será armazenada em options para 
  # agrupar as opções gerais do script, sendo que a string 
  # "Opções principais" passada ao criar o objeto será o texto mostrado
  # antes dos textos com as descrições de cada opção do script, com 
  # exceção da ajuda, que será colocada em um outro grupo único.
  options = parser.add_argument_group("Opções principais")

  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -r ou --run que permite ao usuário executar o script gerado com a 
  # melhor sugestão de configuração para a aplicação escolhida pelo
  # usuário. O parâmetro "action" com a string "store_true" define que a 
  # opção é uma flag (um valor booleano), o parâmetro default define que
  # o valor "default" da opção, se não passada, é False, e o parâmetro
  # "help" define uma descrição para a opção.
  options.add_argument(
    "-r", "--run", 
    action="store_true", 
    default=False, 
    help="Submete o script com a melhor configuração de execução."
  )

  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -j ou --jobname que permite ao usuário dar um nome para o trabalho a
  # ser submetido pelo script gerado com a melhor sugestão de
  # configuração para a aplicação escolhida pelo usuário. O parâmetro 
  # "type" com a classe str define que o parâmetro recebe uma string, o 
  # parâmetro "default" define que o valor default da opção, se não
  # passada, é None, e o parâmetro "help" define uma descrição para a
  # opção.
  options.add_argument(
    "-j", "--jobname", 
    type=str, 
    default=None, 
    help="Nome do trabalho registrado no sistema de submissão."
  )
  
  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -s ou --script que permite ao usuário definir o caminho e o nome do
  # arquivo em que será salvo o script gerado a melhor sugestão de
  # configuração para a aplicação escolhida pelo usuário. O parâmetro 
  # "type" com a classe str define que o parâmetro recebe uma string, o 
  # parâmetro "default" define que o valor default da opção, se não
  # passada, é None, e o parâmetro "help" define uma descrição para a
  # opção.
  options.add_argument(
    "-s", "--script", 
    type=str, 
    default=None, 
    help="Salva o script gerado em um arquivo."
  )

  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -S ou --suggestion que permite ao usuário desabilitar a geração do
  # script de submissão, sendo que a melhor sugestão de configuração
  # será mostrada no terminal em que o usuário executou o script. O
  # parâmetro "action" com a string "store_true" define que a opção é
  # uma flag (um valor booleano), o parâmetro default define que o valor 
  # "default" da opção, se não passada, é False, e o parâmetro "help" 
  # define uma descrição para a opção.
  options.add_argument(
    "-S", "--suggestion", 
    action="store_true", 
    default=False, 
    help="Mostra somente a sugestão para os parâmetros do script."
  )

  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -v ou --verbose que habilita a verbosidade do script de otimização,
  # mostrando diversas informações sobre o processo de escolha da melhor
  # sugestão de configuração.
  options.add_argument(
    "-v", "--verbose", 
    action="store_true", 
    default=False, 
    help="Habilita a verbosidade do script."
  )

  # Adiciona ao grupo de opções gerais, referenciado por options, a opção
  # -l ou --list que lista todas as aplicações que podem ter as suas
  # execuções otimizadas pelo script de otimização. A lista mostra a
  # aplicação com os possíveis nomes que podem ser usados para escolher
  # a aplicação na linha de comando. O parâmetro "action" com a string 
  # "store_true" define que a opção é uma flag (um valor booleano), o 
  # parâmetro default define que o valor "default" da opção, se não 
  # passada, é False, e o parâmetro "help" define uma descrição para a
  # opção.
  options.add_argument(
    "-l", "--list", 
    action="store_true", 
    default=False, 
    help="Lista as aplicações cujas execuções podem ser otimizadas pelo "
         "script."
  )

  # Inicializa a lista das opções de customização para o caso em que o
  # usuário não passou uma aplicação ou que a aplicação não tem uma
  # implementação.
  possible_configuration_options = ['nodes', 'process', 'threads', 'gpus']

  # Descobre a chave da configuração da aplicação no dicionário com as
  # configurações de todas as aplicações, se o nome da aplicação foi 
  # passado pelo usuário logo após o separador "--" estiver associado a
  # um dos possíveis nomes 
  if application_name is not None:
    application_id = find_application_config(applications_config, 
                                             application_name)
    # Verifica se conseguimos identificar a aplicação, para mostrar 
    # corretamente as opções de customização de acordo com a aplicação.
    if application_id is not None:
      # Salva em user_config a referência para o dicionário de 
      # configurações do script de otimização, que é o dicionário 
      # referenciado pela chave 'user' do dicionário com as 
      # configurações da aplicação, cuja referência for armazenada em
      # applications_config
      user_config = applications_config[application_id]['user']

      # Como conseguimos identificar a aplicação, define uma lista com
      # os nomes das opções que podem user usadas pela aplicação ao 
      # customizar as componentes de uma configuração, armazenada em
      # possible_configuration_options . O nome pode ser obtido a partir
      # das chaves do dicionário definido na chave 'suggestions_map' do 
      # dicionário referenciado pela chave 'user' com as configurações
      # do script de configuração, no dicionário com todas as
      # configurações da aplicação, cuja chave no dicionário com as
      # configurações de todas as aplicações applications_configs é dada
      # por application_id. 
      possible_configuration_options = user_config['suggestions_map'].keys()

  # Cria um objeto cuja referência será armazenada em opções para 
  # agrupar as opções de customização dos recursos (componentes) de 
  # cada configuração avaliada, sendo que a string "Opções de 
  # customização" passada ao criar o objeto será o texto mostrado
  # antes dos textos com as descrições de cada opção de customização
  # do script.
  customizar = parser.add_argument_group("Opções de customização")
  
  # Adiciona ao grupo de opções de customização, referenciado por 
  # customizar, a opção -n ou --nodes que permite ao usuário definir os
  # possíveis valores da variável de configuração que define os números 
  # de nós. O uso da opção habilita o uso das configurações
  # otimizadas, e as outras opções referentes às outras variáveis de
  # configuração serão definidas em '1' se não forem definidas pelo
  # usuário. O parâmetro "type" com a classe str define que o
  # parâmetro usa strings, o parâmetro "nargs" com a string "+"
  # indica que o parâmetro recebe uma ou mais strings (devido ao
  # "type" ser "str"), o parâmetro "default" define que o valor
  # default da opção, se não passada, é None, e o parâmetro "help"
  # define uma descrição para a opção. A opção somente será
  # adicionada a lista de customização das componentes somente se a
  # aplicação poder definir o recurso alocado pela componente.
  if 'nodes' in possible_configuration_options:
    customizar.add_argument(
      "-n", "--nodes", 
      type=str, 
      nargs="+", 
      default=None, 
      help=textwrap.dedent
      (
        """\
          Lista com os possíveis números de nós, se a aplicação usa 
          múltiplos nós.
          Usada conjuntamente com as outras opções de configuração, que terão
          os valores padrão se não forem usadas.
          Cada elemento da lista está no formato i:e:s, onde i é o número 
          inicial, f é o final e s é o passo.
          Pode-se omitir o i, que será igual a 1, o e, que será igual a i, e o
          s, que será igual a 1.
          Default 1:1.

            Exemplos: -n 1 2:10:2 -> Nós: 1, 2, 4, 6, 8, 10.
                      -n :10:2    -> Nós: 1, 3, 5, 7, 9.
                      -n 1:5      -> Nós: 1, 2, 3, 4, 5.                                                                 
        """
      )
    )                      

  # Adiciona ao grupo de opções de customização, referenciado por 
  # customizar, a opção -p ou --process que permite ao usuário
  # definir os possíveis valores da variável de configuração que
  # define o números de processos por nó. O uso da opção habilita o
  # uso das configurações otimizadas, e as outras opções referentes
  # às outras variáveis de configuração serão definidas em '1' se
  # não forem definidas pelo usuário. O parâmetro "type" com a
  # classe str define que o parâmetro usa strings, o parâmetro 
  # "nargs" com a string "+" indica que o parâmetro recebe uma ou
  # mais strings (devido ao "type" ser "str"), o parâmetro "default" 
  # define que o valor default da opção, se não passada, é None, e o
  # parâmetro "help" define uma descrição para a opção. A opção
  # somente será adicionada a lista de customização das componentes
  # somente se a aplicação poder definir o recurso  alocado pela
  # componente.
  if 'process' in possible_configuration_options:
    customizar.add_argument(
      "-p", "--process", 
      type=str, 
      nargs="+", 
      default=None, 
      help=textwrap.dedent(
        """\
          Lista com os possíveis números de processos, se a aplicação usa 
          múltiplos processos por nó.
          Usada conjuntamente com as outras opções de configuração, que terão
          os valores padrão se não forem usadas.
          Cada elemento da lista está no formato i:e:s, onde i é o número 
          inicial, f é o final e s é o passo.
          Pode-se omitir o i, que será igual a 1, o e, que será igual a i, e o
          s, que será igual a 1.
          Default 1:1.

          Exemplos: -p 1 2:      -> Processos: 1, 2.
                    -p 1 :3:1    -> Processos: 1, 2, 3.
                    -p :3 6:12:3 -> Processos: 1, 2, 3, 6, 9, 12.                                                                  
        """
      )
    )

  if 'threads' in possible_configuration_options:
    # Adiciona ao grupo de opções de customização, referenciado por
    # customizar, a opção -t ou --threads que permite ao usuário
    # definir os possíveis valores da variável de configuração que
    # define o números de threads por nó. O uso da opção habilita o uso 
    # das configurações otimizadas, e as outras opções referentes às 
    # outras variáveis de configuração serão definidas em '1' se não 
    # forem definidas pelo usuário. O parâmetro "type" com a classe str
    # define que o parâmetro usa strings, o parâmetro "nargs" com a
    # string "+" indica que o parâmetro recebe uma ou mais strings
    # (devido ao "type" ser "str"), o parâmetro "default" define que o
    # valor default da opção, se não passada, é None, e o parâmetro
    # "help" define uma descrição para a opção. A opção somente será
    # adicionada a lista de customização das componentes somente se a
    # aplicação poder definir o recurso  alocado pela componente.
    customizar.add_argument(
      "-t", "--threads", 
      type=str, 
      nargs="+", 
      default=None, 
      help=textwrap.dedent(
        """\
          Lista com os possíveis números de threads, se a aplicação usa 
          múltiplas threads por nó.
          Usada conjuntamente com as outras opções de configuração, que terão  
          os valores padrão se não forem usadas.
          Cada elemento da lista está no formato i:e:s, onde i é o número 
          inicial, f é o final e s é o passo.
          Pode-se omitir o i, que será igual a 1, o e, que será igual a i, e o
          s, que será igual a 1.
          Default 1:1.

          Exemplos: -t 1 2:24:2 -> Threads: 1, 2, 4, 6, 8, 10, 12, 14, 16,  
                                            18, 20, 22, 24
                    -t 2 :24:8  -> Threads: 2, 24, 32, 40, 48.
                    -t 2 24 48  -> Threads: 2, 24, 48.  
        """
      )
    )

  if 'gpus' in possible_configuration_options:
    # Adiciona ao grupo de opções de customização, referenciado por
    # customizar, a opção -g ou --gpus que permite ao usuário
    # definir os possíveis valores da variável de configuração que
    # define o números de GPUS por nó. O uso da opção habilita o uso
    # das configurações otimizadas, e as outras opções referentes às
    # outras variáveis de configuração serão definidas em '1' se não 
    # forem definidas pelo usuário. O parâmetro "type" com a classe
    # str define que o parâmetro usa strings, o parâmetro "nargs"
    # com a string "+" indica que o parâmetro recebe uma ou mais 
    # strings (devido ao "type" ser "str"), o parâmetro "default" 
    # define que o valor default da opção, se não passada, é None, e
    # o parâmetro "help" define uma descrição para a opção. A opção
    # somente será adicionada a lista de customização das componentes
    # somente se a aplicação poder definir o recurso  alocado pela
    # componente.
    customizar.add_argument(
      "-g", "--gpus", 
      type=str, 
      nargs="+", 
      default=None, 
      help=textwrap.dedent(
        """\
          Lista com os possíveis números de gpus, se a aplicação usa 
          múltiplas gpus por nó.
          Usada conjuntamente com as outras opções de configuração, que terão
          os valores padrão se não forem usadas.
          Cada elemento da lista está no formato i:e:s, onde i é o número 
          inicial, f é o final e s é o passo.
          Pode-se omitir o i, que será igual a 1, o e, que será igual a i, e o
          s, que será igual a 1.
          Default 1:1.

          Exemplos: -g 1 2:4:2 -> GPUs: 1, 2, 4.
                    -g 2 :4:1  -> GPUs: 1, 2, 3, 4
                    -g 3 1 4  -> GPUs: 1, 3, 4.  
        """
      )
    )

  # Cria um objeto cuja referência será armazenada em aid para criar 
  # um grupo somente com a opção de ajuda, sendo que a string  "Ajuda" 
  # passada ao criar o objeto será o texto mostrado antes do texto da 
  # opção de ajuda.
  aid = parser.add_argument_group("Ajuda")

  # Adiciona ao grupo de ajuda, referenciado por ajuda, a opção -h ou
  # --help que mostra a ajuda do script de otimização, com a descrição
  # da linha de comando e quais são as opções disponíveis e como elas
  # devem ser usadas. O parâmetro "action" com a string "help" define 
  # que a opção é uma opção de ajuda, e o parâmetro "help" define uma 
  # descrição para a opção.
  aid.add_argument(
    "-h", "--help", 
    action="help", 
    help="Mostra esta mensagem de ajuda e sai."
  )

  # Processa as opções passadas ao script de otimização, que inclui as
  # opções relacionadas ao script de submissão gero com base na melhor 
  # sugestão de configuração, e outros parâmetros, como o para listar as
  # aplicações que podem ser otimizadas, a opção de ajuda, e as opções 
  # de customização das componentes de uma configuração, e a opção de
  # verbosidade.
  user_args = parser.parse_args(script_args)

  # Verifica se o usuário não passou um parâmetro que não necessita do
  # nome da aplicação e seus parâmetros. No momento, a opção de listar
  # as aplicações que podem ser otimizadas é a única opção que não 
  # precisa do nome da aplicação (a opção de ajuda automaticamente 
  # mostra a ajuda e finaliza o script).
  application_name_needed = not user_args.list 

  # Vamos primeiramente verificar se é necessário passar o nome da
  # aplicação, caso não sejam usadas opções da linha de comando que não
  # obriguem a passagem do nome da aplicação.
  if application_name_needed:
    # Se application_args for None, então o usuário tentou executar o 
    # script sem usar o separador "--" ou não passou pelo menos o nome 
    # da aplicação e um parâmetro da aplicação depois dele. 
    if application_args is None:
      # Como o usuário não passou o nome da aplicação, precisamos 
      # informar um erro para o usuário informando que é necessário 
      # fornecer o nome da aplicação.
      print("⚠️ Não foi definido o nome da aplicação e pelo menos um "
            "argumento da aplicação!")
      
      # Como ocorreu um erro devido ao usuário não fornecer a aplicação,
      # mostramos a ajuda do script.
      parser.print_help()
    elif application_id is None:
    # Se o usuário passou um nome da aplicação, que na verdade é um nome
    # do executável, e se application_id for None, então a aplicação não
    # é uma das que podem ser otimizadas pelo script de otimização. 
      print(f"⚠️ A otimização da execução da aplicação {application_args[0]} "
            "ainda não é suportada!")
    else:
      # Verifica se existem parâmetros obrigatórios logo após o nome da
      # aplicação. A verificação precisará ser feita se a chave 
      # 'required_initial_params' estiver definida no dicionário 
      # da aplicação referenciado pela chave 'user' do dicionário com as 
      # configurações da aplicação, que é o dicionário com as 
      # configurações de aplicação usadas pelo script de otimização.
      if 'required initial params' in user_config: 
        # Como a chave existe, então temos parâmetros obrigatórios no
        # depois do nome do executável da aplicação. Isso ocorre, por
        # exemplo, com o GROMACS, que exigirá o comando "mdrun" logo 
        # após o nome do executável da aplicação. Como precisamos 
        # verificar esses parâmetros, armazenamos referência da lista 
        # definida pela chave 'required_initial_params' em 
        # required_initial_params para facilitar o acesso a essa lista.
        required_initial_params = user_config['required_initial_params']

        # Verifica se o número de parâmetros passados pelo usuário é 
        # menor do que o número de parâmetros obrigatórios.
        if len(application_args) < len(required_initial_params):
          # Como o número de parâmetros passados pelo usuário é menor do
          # que o número de parâmetros obrigatórios, então imprimimos 
          # uma mensagem de erro informando que os parâmetros 
          # obrigatórios não foram passados,
          print("❌ Parâmetros obrigatórios da aplicação "
                f"{application_name} não foram passados. São necessários "
                "os seguintes parâmetros obrigatórios: "
                f"{', '.join(required_initial_params)}")

          # Como não temos os parâmetros obrigatórios, então retornamos
          # None para os três elementos da tupla para indicar que um
          # erro ocorreu ao processar os parâmetros da aplicação.
          return None, None, None
        
        # Como o número de parâmetros passados pelo usuário da aplicação
        # é maior ou igual ao número de parâmetros obrigatórios, então
        # vamos verificar se os parâmetros obrigatórios foram passados 
        # corretamente, ou seja, se os parâmetros obrigatórios estão na 
        # mesma ordem que a lista de parâmetros obrigatórios definida 
        # pela lista required_initial_params. 
        for i, param in enumerate(required_initial_params):
          # Verifica se o parâmetro obrigatório na posição i da lista
          # required_initial_params é igual ao parâmetro passado pelo 
          # usuário na posição i da lista application_args, com os 
          # parâmetros da aplicação passados por ele.
          if application_args[i] != param:
            # Como o parâmetro obrigatório da posição i não teve o valor
            # correto, então imprimimos uma mensagem de erro informando
            # que um parâmetro obrigatório da aplicação não foi passado 
            # corretamente,
            print(f"❌ Parâmetro obrigatório da aplicação "
                  f"{application_name} incorreto. Esperado: {param}, "
                  f"passado: {application_args[i]}")

          # Como não temos os parâmetros obrigatórios, então retornamos
          # None para os três elementos da tupla para indicar que um
          # erro ocorreu ao processar os parâmetros da aplicação.
          return None, None, None

        # Remove da lista de parâmetros da aplicação, os parâmetros
        # obrigatórios, que são os primeiros elementos da lista 
        # application_args, para que a lista application_args  contenha 
        # somente os parâmetros opcionais da aplicação e as opções da
        # aplicação (os parâmetros e opções obrigatórias, mas não fixas,
        # usadas no treinamento diretamente ou após serem convertidos
        # serão verificados depois quando processarmos os parâmetros de
        # aplicação passados pelo usuário que usaremos).    
        application_args = application_args[len(required_initial_params):]
    
  # Retorna a tupla composta pelo objeto da classe NameSpace com os 
  # parâmetros do script de otimização, se o usuário usou o separador
  # da aplicação e passou pelo menos dois parâmetros, pois precisamos
  # usar pelo menos um parâmetro da aplicação, ou None se os parâmetros
  # não foram passados ou somente foi passado o nome da aplicação, e uma
  # referência para o objeto parser.
  return user_args, application_args, application_id

def get_type(type_name):
  """
  Função para retornar a classe do Python associada a um tipo definido 
  por uma string e retornar uma referência para a classe correspondente
  do Python. Esta string é usada ao definir os tipos dos parâmetros da
  aplicação que os usuários precisam necessariamente passar ao otimizar
  a aplicação. No momento, são três tipos identificados pela string dada
  como parâmetro:

  "integer": o tipo é um inteiro, então é retornada uma referência para
  a classe int do Python.
  "floating-point": o tipo é um número de ponto flutuante, então é
  retornada uma referência para a classe float do Python.
  "string": o tipo é uma string, então é retornada uma referência para
  a classe str do Python.

  
  Parâmetros:
      type_name (str): Nome do tipo, sendo "integer" para inteiros, 
                       "floating-point" para números de ponto flutuante
                       ou "string" para uma string. Se o tipo for
                       inválido, o tipo é considerado como string.
                   
  Retorna: 
    <class int>: Se a string dada em type_name for "integer".
    <class 'float'>: Se a string dada em type_name for "floating-point".
    <class 'str'>: Se a string dada em type_name for "string" ou
                   inválida.    
  """

  # Dicionário auxiliar que mapeia cada tipo, identificado pela string
  # que define uma chave do dicionário, e o valor desta chave, que é uma
  # referência para a classe do tipo correspondente à chave em Python.
  # 
  # - A chave "integer" tem uma referência para a classe int.
  # - A chave "floating-point" tem uma referência para a classe float.
  # - A chave "string" tem uma referência para a classe str.
  types_map = {
    'integer': int,
    'floating-point': float,
    'string': str
  }

  # Usa a função get do dicionário para retornar a referência para a 
  # classe identificada pela chave type_name, se esta chave existir, ou
  # o valor default com a referência para a classe str se a chave (ou
  # seja, o tipo dado em type_name) não existir.
  return types_map.get(type_name, str)    

def get_options_suggestion(suggestion_args):
  """
  Função para converter uma das componentes de uma configuração, ou
  seja, uma das variáveis de configuração como o número de nós, de
  processos por nó, ou de threads por processo. Para cada opção, o
  formato geral da opção é uma lista de strings, separados por espaços,
  no formato início:fim:incremento. Em cada string, pode ser omitido
  cada um dos componentes. Se o início for omitido, ele será 1. Se o fim
  for omitido, ele será igual ao início, e se o incremento for omitido,
  ele será igual a 1. Exemplos:

  2:12:2 -> 2, 4, 6, 8, 10 e 12.
  :4: -> 1, 2, 3 e 4.
  4::2 12:24:4 -> 4, 12, 16, 20 e 24. 
  :: 6:10: -> 1, 6, 7, 8, 9 e 10

  Parâmetros:
    suggestion_args (list[str] | None): Se for uma lista de strings com
                                        os parâmetros, sendo que cada
                                        string precisa estar no formato
                                        dado anteriormente. Se for None, 
                                        processa uma lista com uma única
                                        string '1:1'.

  Retorna: 
    list[int] | None: Se todas as strings da lista foram processadas 
                      corretamente, ou seja início, fim e incremento
                      eram números inteiros, retorna uma lista de
                      inteiros com todos os possíveis valores diferentes
                      definidos pelas strings da lista, como mostrado
                      nos exemplos anteriores, ou None, se algum erro
                      ocorrer ao processar uma das strings.
  """

  # Inicializa a lista que armazenará os valores definidos pelas strings
  # da passadas na lista suggestion_args, com uma lista vazia, pois
  # ainda não processamos nenhuma string da lista suggestion_args.
  options = []

  # Se suggestion_args for None, então será processada uma lista fixa.
  if suggestion_args is None:
    # A lista fixa será composta por uma única string '1:1'
    # representando a lista de inteiros composta somente pelo inteiro 1.
    suggestion_args = ['1:1']

  # Avalia cada string da lista suggestion_args, sendo que a string a
  # ser avaliada é referenciada pela variável args.
  for arg in suggestion_args:
    # Tenta processar a lista, gerando uma exceção, que será capturada
    # se, ao  converter início, fim ou incremento da string
    # "início:fim:incremento", se existirem, a string não puder ser
    # convertida para um número inteiro.
    try:
      # Como vimos, o formato de cada string da lista pode ser 
      # início:fim:incremento, e não existir início, início = 1, se não
      # existir fim, fim = início e se não existir incremento,
      # incremento = 1.

      # Primeiramente verificamos se a string tem pelo menos um ":".
      if ':' in arg:
        # Se existir pelo menos um ":", usamos a função split do objeto
        # str do Python para dividir a string em arg em várias strings,
        # usando o ":" como o separador das strings. A função retorna
        # uma lista com as strings definidas pela divisão nos
        # separadores ":", cuja referência será armazenada em params.
        # Como temos pelo menos um ":", então a string poderá ter ou não
        # o incremento. Em qualquer caso, o incremento sera o terceiro
        # parâmetro da lista params.
        params = arg.split(':')

        # O primeiro parâmetro sempre será início, mesmo quando não for
        # definido, pois neste caso a string seria vazia, já que não tem
        # nenhum caractere antes do primeiro ":". Este parâmetro será a
        # string que começa na posição inicial (0) de arg até a posição
        # anterior a do primeiro ":". A função strip do objeto str é
        # usada para remover eventuais espaços que existam entre o
        # possível inteiro que vamos posteriormente tentar converter.
        str_start = params[0].strip()

        # Verifica se o tamanho da string str_start é maior do que 0.
        if len(str_start) > 0:
          # Se o tamanho for maior do que 0 (o que ocorrerá se não
          # existirem separadores e arg não for uma string vazia ou se
          # existir pelo menos um separador e ele não for o primeiro
          # caractere de arg), tenta converter str_start para inteiro e
          # armazena o valor em start.
          start = int(str_start) 
        else:
          # Se o tamanho da string str_start for 0, então define o valor
          # de start para 1.
          start = 1   

        # O segundo parâmetro sempre será fim, mesmo quando não for
        # definido, pois neste caso a string seria vazia, já que não tem
        # nenhum caractere depois do primeiro ":" e o final da string,
        # se não existir um segundo ":", ou seja, incremento não foi
        # definido, ou entre o primeiro e o segundo ":". Este parâmetro
        # será a string que começa na posição após a posição do primeiro
        # ":" até o caractere final, se o segundo ":" não existir, ou a
        # strings entre os dois caracteres ":" em caso contrário. A
        # função strip do objeto str é usada para remover eventuais
        # espaços que existam entre o possível inteiro que vamos 
        # posteriormente tentar converter.
        str_end = params[1].strip()

        # Verifica se o tamanho da string str_end é maior do que 0.
        if len(str_end) > 0:
          # Se o tamanho for maior do que 0 (o que ocorrerá se existir
          # somente um separador e existirem caracteres depois dele ou
          # dois separadores e existirem caracteres entre estes
          # separadores), tenta converter str_end para inteiro e armazena
          # o valor em end.
          end = int(str_end) 
        else:
          # Se o tamanho da string str_end for 0, então define o valor de
          # end igual ao de start convertido anteriormente.
          end = start

        # Verificamos se existem pelo menos dois separadores ":", o que
        # implica que a lista params terá duas ou mais strings.
        if len(params) > 2:
          # Se existirem pelo menos três strings em params, então temos
          # pelo menos dois separadores ":" e o incremento será a
          # terceira string de params. Se separadores adicionais forem
          # usados, no momento eles serão ignorados. O incremento será a
          # string depois do segundo separador até o final, se não
          # existir um terceiro separador (que não seria correto), ou
          # até antes deste separador, em caso contrário. Novamente a
          # string pode ser vazia se não existirem caracteres definidos
          # por uma das strings descritas anteriormente.
          # TODO: Será que deveríamos dar um erro caso len(params) for
          # maior do que 3?
          str_step = params[2].strip()
        else:
          # Se params tiver menos do que 3 strings, então o incremento
          # não foi definido porque somente foi usado um ":", logo o
          # incremento será definido com o inteiro 1.
          str_step = "1"

        # Verifica se o tamanho da string str_step é maior do que 0.
        if len(str_step) > 0:
          # Se o tamanho for maior do que 0 (o que ocorrerá se dois ou
          # mais separadores foram definidos e existia uma string não
          # vazia, ou um ou nenhum separador foi definido e a string foi
          # definida para "1"), tenta converter str_step para inteiro e
          # armazena o valor em step.
          step = int(str_step) 
        else:
          # Se o tamanho da string str_step for 0, então define o valor
          # de step para 1.
          step = 1

        # Uma vez definidos start, end e step, usamos a função range do
        # Python para gerar os valores entre start e end, com
        # incrementos dados em step, lembrando que, como o range não
        # inclui o ultimo valor, devemos então passar end+1. Depois,
        # usamos a função extend da lista do Python para inserir todos
        # os inteiros definidos entre start e end, inclusos, em
        # incrementos step na lista options com os valores definidos
        # pelas strings em suggestion_args. 
        options.extend(range(start, end+1, step))  
      else:
        # Se não existirem separadores ":" na string arg, então ela é
        # composta por uma string que deveria ser início e ser um número
        # inteiro, logo tentaremos converter arg para inteiro e, se
        # nenhuma exceção ocorrer, armazenamos o valor convertido em
        # param.
        param = int(arg)

        # Como arq tinha somente um inteiro que foi convertido de string
        # para inteiro e armazenado em param, adicionamos este inteiro a
        # lista options com os valores definidos pelas strings em
        # suggestion_args. 
        options.append(param)

    # Verifica se alguma exceção ocorreu ao fazer uma das conversões
    # para inteiro descritas anteriormente.    
    except Exception as e:
      # Se ocorrer alguma exceção, indicando um erro ao tentar converter
      # os inteiros, é retornado None ao invés da lista.
      return None
  
  # Como podem ser gerados valores duplicados ao processar as strings em
  # suggestion_args, usamos o troque de converter a lista em conjunto
  # para remover os valores duplicados e depois geramos uma lista com
  # esses valores ordenados usando a função sorted.
  options = sorted(list(set(options)))

  # Retorna a lista dos valores definidos pelas strings em
  # suggestion_args se nenhum erro ocorreu, ou None se algum erro
  # ocorreu ao processar uma das strings em suggestion_args.
  return options

def process_application_params(application_name, application_args, 
                               script_config):
  """
  Função para ler e os argumentos da aplicação que precisam
  necessariamente ser passados pelos usuários que desejam otimizar a
  execução dessa aplicação. Os argumentos dependerão da aplicação para
  a qual o usuário deseja otimizar a sua execução, e serão definidos no
  dicionário com as configurações da aplicação, associadas ao script de
  otimização (definidas pela chave 'user' do dicionário com todas as
  configurações da aplicação). Os argumentos da aplicação são definidos
  em um dicionário acessado pela chave 'user_options' do dicionário com
  as configurações do script para a aplicação, sendo que cada chave do
  dicionário define o nome do argumento e o conteúdo define os campos
  necessários para criar uma opção usando a função add_argument do
  objeto da classe argparse.ArgumentParser definido para processar os
  parâmetros. Depois de ler os argumentos, são feitas as conversões 
  necessárias para que os argumentos possam ser usados ao treinar os
  modelos, usando a função convert_user_params, sendo que vimos que 
  existem três conversões, copiar o argumento usando o mesmo valor
  passado pelo usuário, determinar o tamanho de um argumento que é o
  caminho para um arquivo, ou obter um novo argumento usando alguns dos
  argumentos passados pelo usuário e uma tabela de mapeamento. Por
  exemplo, o RAxML tem dois argumentos, o bootstrap e o caminho do
  arquivo de entrada, sendo que o caminho do arquivo será usado para o
  obter o tamanho do arquivo que será efetivamente usado ao treinar o
  modelo.

  Parâmetros:
    application_name (str): Nome da aplicação passado na linha de
                            comando do script pelo usuário. Este
                            parâmetro é usado para mostrar o nome da
                            aplicação usado pelo usuário na linha de
                            comando do script ao mostrar a ajuda com os
                            parâmetros que precisam obrigatoriamente ser
                            passados pelo usuário.
    application_args list[str]: Lista com todos os parâmetros da 
                                aplicação passados pelo usuário. A lista
                                não inclui o nome da aplicação.
    script_config (dict): Dicionário com as configurações da aplicação
                          definida internamente pelo seu nome
                          application_id, com as configurações desta
                          aplicação para o script de otimização. É a
                          chave 'user' do dicionário com as
                          configurações dessa aplicação. Nesta função,
                          usamos a chave 'user_options' que é um
                          dicionário que define as opções que devem ser
                          passadas pelo usuário.

  Retorna:
    tupla: Uma tupla em que o primeiro elemento são os argumentos da
           aplicação obrigatórios, que foram passados pelo usuário, em
           um objeto argparse.Namespace, e o segundo elemento uma lista
           de strings com os parâmetros da aplicação não obrigatórios e
           não necessários ao fazer as predições. 
  """
  
  # Inicializa o analisador dos parâmetros da aplicação, com
  # uma descrição informando que são parâmetros obrigatórios (parâmetro
  # "description"), o nome da aplicação passado pelo usuário na linha
  # de comando do script (parâmetro prog). Também informamos que vamos
  # definir uma ajuda (help) customizada, necessário para escrever a
  # ajuda em português (parâmetro "add_help" com o valor False), e uma 
  # classe de formatação, necessária para lidar com múltiplas linhas e,
  # no nosso caso, que definimos um objeto da classe customizada 
  # CustomFormatter, mudar o nome na descrição da linha de comando do
  # inglês "usage:" para o português "uso" (parâmetro "formatter_class"
  # com a referência para a classe CustomFormatter customizada para
  # mostrar o "uso"). 
  parser_application = argparse.ArgumentParser(
    description="Esta ajuda descreve os parâmetros da aplicação que "
                "precisam ser obrigatoriamente definidos.", 
    prog=application_name, 
    add_help=False, 
    formatter_class=CustomFormatter
  )

  # Armazena a referência para o dicionário com os parâmetros da
  # aplicação na variável application_params.
  application_params = script_config['user_options']

  # Cria um objeto cuja referência será armazenada em options para 
  # agrupar as opções gerais do script, sendo que a string 
  # "Opções principais" passada ao criar o objeto será o texto mostrado
  # antes dos textos com as descrições de cada opção do script, com 
  # exceção da ajuda, que será colocada em um outro grupo único.
  options = parser_application.add_argument_group("Opções principais")

  # Cria um objeto cuja referência será armazenada em aid para criar 
  # um grupo somente com a opção de ajuda, sendo que a string  "Ajuda" 
  # passada ao criar o objeto será o texto mostrado antes do texto da 
  # opção de ajuda.
  aid = parser_application.add_argument_group("Ajuda")

  # Vamos adicionar a ajuda customizada para cada aplicação, definida
  # pelo dicionário armazenado em application_params, sendo que a chave
  # define o nome da opção que é armazeno em param durante o laço.
  for param in application_params.keys():
    # Adiciona ao grupo de opções gerais, referenciado por options, a 
    # opção definida pela chave param. O campo 'params' do dicionário
    # application_params define os parâmetros para a opção em uma lista
    # de strings. O parâmetro "required" igual a True diz que esta
    # opção é na verdade obrigatória, pois representa um dos parâmetros
    # da aplicação que precisam ser passados pelo usuário. O parâmetro
    # "help" define uma descrição para a opção, em uma string definida
    # pela chave 'help' do dicionário application_params. O parâmetro
    # "type" define o tipo do parâmetro como uma classe do Python, sendo
    # que a chave 'type' do dicionário application_params define uma
    # string representando o tipo parâmetro que é convertida para a
    # classe correspondente do Python usando a função get_type. O último
    # parâmetro "dest" define que o nome do campo, no objeto Namespace
    # retornado pelo parser, com o valor da opção passado pelo usuário.
    options.add_argument(
      *application_params[param]['params'], 
      required=True, 
      help=application_params[param]['help'], 
      type=get_type(application_params[param]['type']), 
      dest=param    
    )

  # Adiciona ao grupo de ajuda, referenciado por aid, a opção -h ou
  # --help que mostra a ajuda do script de otimização, com a descrição
  # da linha de comando e quais são as opções disponíveis e como elas
  # devem ser usadas. O parâmetro "action" com a string "help" define 
  # que a opção é uma opção de ajuda, e o parâmetro "help" define uma 
  # descrição para a opção.
  aid.add_argument(
    "-h", "--help", 
    action="help", 
    help="Mostra esta mensagem de ajuda e sai."
  )

  # Converte os argumentos da aplicação para o dicionário a ser usado
  # pela função de predição. Usamos a função parse_known_args porque
  # somente vamos processar os parâmetros da aplicação que são
  # obrigatórios, os outros somente serão usados ao gerar o script de
  # submissão. A função retorna um objeto argparse.Namespace com os
  # parâmetros processados da aplicação e uma lista de strings em
  # other_applications_params com os outros parâmetros da aplicação que
  # não foram processados (por enquanto, não estamos usando este ]
  # parâmetro, porque no stript de submissão passamos todos os
  # parâmetros da aplicação como definidos pelo usuário na linha de
  # comando do script).                               
  (
    required_application_params, other_applications_params
  ) = parser_application.parse_known_args(application_args)

  # Retorna uma tupla, em que o primeiro elemento são os argumentos da
  # aplicação obrigatórios e passados pela linha de comando, e o segundo
  # argumento é o dicionário com esses argumentos convertidos para os 
  # usados ao treinar os modelos e fazer as predições, ou None se algum
  # erro ocorreu durante as conversões.
  return required_application_params, other_applications_params

def convert_user_params(required_application_params, conversions, 
                        application_configs_dir):
  """
  Função para converter um ou mais parâmetros da aplicação passados
  diretamente pelo usuário, em um ou mais parâmetros da aplicação que
  efetivamente foram usados ao treinar os modelos. No momento, temos as
  seguintes operações, definidas no dicionário conversions, sendo que a
  chave define a operação:

  "copy": O parâmetro da aplicação definido pelo usuário é usado
          diretamente ao treinar os modelos, e será copiado para o
          parâmetro da aplicação correspondente usado ao treinar o
          modelo, que pode ter ou não o mesmo nome do parâmetro da
          aplicação fornecido pelo usuário, mas sempre usará o mesmo
          parâmetro passado diretamente pelo usuário.
  "filesize": Supõe que o usuário passou, como um dos parâmetros da
              aplicação, um nome do arquivo, e que foi efetivamente
              usado, ao treinar os modelos, o tamanho deste arquivo no
              disco.
  "map": Define que um parâmetro da aplicação, usado ao treinar os
         modelos, é definido a partir de uma tabela no formato csv, em
         que cada linha define os possíveis valores para os parâmetros
         da aplicação definidos pela operação de mapeamento, sendo que
         cada parâmetro obrigatoriamente terá uma coluna nessa tabela, e
         também uma coluna que define, para este parâmetro o seu valor
         considerando os valores dos parâmetros da aplicação definidos
         pelos valores das colunas, associadas aos parâmetros da
         aplicação usados no mapeamento, desta linha. Por exemplo, no
         benchmark NPB, supondo um caso de teste hipotético em que o
         usuário escolheria um dos benchmarks usados ao treinar os
         modelos, bt-mz, lu-mz e sp-mz, e uma das classes também usadas
         ao treinar os modelos, A, B, C ou D, que existirá um
         mapeamento, no caso em uma mesma tabela armazenada em um
         arquivo .csv, para cada parâmetro de aplicação efetivamente
         usado ao treinar os modelos, ou seja, Zone X, Zone Y,
         iteration, Grid X, Grid Y e GridZ. Neste arquivo .csv, que será
         lido e convertido em um DataFrame do Pandas, existirá uma linha
         para cada combinação de benchmark e classe, uma coluna para o
         benchmark, classe e cada uma das variáveis Zone X, Zone Y,
         iteration, Grid X, Grid Y e GridZ usadas ao treinar os modelos,
         sendo que uma linha para uma combinação de benchmark e classe
         definirá o valor de cada uma das variáveis usadas ao treinar os
         modelos, como foi definido na tabela com as relação entre
         benchmark, classe, Zone X, Zone Y, iteration, Grid X, Grid Y e
         GridZ dada no artigo estendido do SSCAD.
  "function": Define que um parâmetro da aplicação, usado ao treinar os
              modelos, é definido a partir de uma função que recebe como
              parâmetros um ou mais parâmetros da aplicação passados
              diretamente pelo usuário, e que retorna o valor do
              parâmetro da aplicação usado ao treinar os modelos. A
              função é definida em um arquivo .py, que será importado
              dinamicamente, e a função a ser usada é definida pelo nome
              da função, que será chamada com os parâmetros passados pelo
              usuário, que são definidos na tupla associada a chave
              "function" do dicionário conversions. A função deve 
              retornar o valor do parâmetro da aplicação usado ao 
              treinar os modelos, que pode ser um inteiro ou um número
              de ponto flutuante ou uma string, dependendo do parâmetro
              da aplicação. 

  Parâmetros:
    required_application_params (NameSpace): Objeto com todos os
                                             parâmetros da aplicação e
                                             os seus valores, passados
                                             pelo usuário como
                                             parâmetros da aplicação na
                                             linha de comando do script
                                             de otimização. Os
                                             parâmetros são obtidos 
                                             usando um objeto da classe 
                                            argparse.ArgumentParser do
                                            Python, a mesma usadas para
                                            processar os parâmetros do
                                            script de otimização.       
    conversions: (dict[tuple]): lista com as conversões a serem feitas, 
                                baseadas nas variáveis de aplicação
                                definidas em required_application_params,
                                sendo cada chave o nome da variável da
                                aplicação usada ao treinar os modelos, e
                                a tupla associada a essa chave definindo
                                a conversão usada para obter o valor
                                dessa variável. O primeiro elemento de
                                uma dessas tuplas é o nome da conversão,
                                como definido anteriormente. Os demais
                                elementos dependerão da conversão. Para
                                as conversões "copy" e "filesize", o
                                segundo elemento é o nome da variável de
                                aplicação usada na conversão com o valor
                                passado pelo usuário definido em
                                required_application_params. Já para a
                                operação "map", o segundo até o
                                penúltimo elemento são as variáveis
                                usadas no mapeamento, também definidas
                                pelos usuários em
                                required_application_params, usadas ao
                                gerar o valor da aplicação associado à
                                chave que referência a tupla, e o último
                                elemento é o nome do arquivo .csv com a
                                tabela com os  mapeamentos. 
  application_configs_dir (Path): Diretório com os arquivos de
                                  configuração,  que é necessário porque
                                  todas as tabelas de conversão usadas
                                  pela operação "map" serão armazenadas.

  Retorna: 
    dict | None: Se nenhum erro ocorrer durante as conversões, retorna
                 um dicionário que define, para cada variável da
                 aplicação usadas nos treinamentos e definida por uma
                 das chaves no dicionário conversions com todas as
                 variáveis de aplicação a serem convertidas e usadas nos
                 treinamentos, o seu valor após a conversão, que poderá
                 ser um inteiro ou um número de ponto flutuante dependo
                 da variável da aplicação. Porém, se algum erro de
                 conversão ocorrer, retorna None para informar que pelo
                 menos uma conversão não foi feita.
  """

  def copy_func(*args):
    """
      Função para simplesmente copiar o valor de uma variável de
      aplicação definida pelo usuário. A tupla, neste caso, terá somente
      uma componente que será o nome da variável definida pelo usuário
      da qual deveremos copiar o valor.

      Parâmetros:
        args (tuple): tupla com somente um elemento, uma string com o
                      nome da variável de aplicação, passada pelo
                      usuário, a ter o seu valor copiado.

      Retorna: 
        int | float: Como a conversão é de cópia, retorna diretamente o
                     valor da variável definido pelo usuário do script
                     de otimização, que pode ser um int ou um float, já
                     que essa variável será usada ao fazer predições em
                     um modelos de regressão.
    """
    # Como todas as variáveis da aplicação definidas pelo usuário estão
    # armazenadas objeto da classe NameSpace required_application_params,
    # então verificamos se essa tupla tem um campo com o nome dado em
    # args[0]. Caso o nome não exista, que seria um erro no código do
    # script de otimização, a exceção "KeyError" é gerada pela função
    # getattr e capturada pelo bloco try que usa a função copy_func, e o
    # erro informado ao usuário, para ser reportado a equipe de suporte
    # do script de otimização. Se o nome da variável de aplicação for
    # válido, getattr retorna o valor desta variável.
    return getattr(required_application_params, args[0])

  def filesize_func(*args):
    """
      Função para obter o tamanho do arquio definido por uma variável de 
      aplicação definida pelo usuário. A tupla, neste caso, terá somente
      uma componente que será o nome da variável definida pelo usuário
      que conterá o caminho completo do arquivo para o qual desejamos
      obter o tamanho. 

      Parâmetros:
        args (tuple): tupla com somente um elemento, uma string com o
                      nome da variável de aplicação, passada pelo
                      usuário, com o caminho completo do nome do
                      arquivo, dado pelo usuário, para o qual vamos
                      calcular o tamanho e usar como uma das variáveis
                      de aplicação ao fazer as predições nos modelos.

      Retorna: 
        int | None: Se o caminho do arquivo dado no único elemento da
                    tupla for válido, ou seja, é o caminho de um arquivo
                    que existe e está acessível pelo usuário, retorna o
                    tamanho desse arquivo em bytes. Em caso contrário,
                    ou seja, não foi possível obter o tamanho devido ao
                    caminho ser de um arquivo inexistente, um diretório
                    ou algum outro tipo de objeto do sistema de
                    arquivos, retorna None.
    """
    # Como todas as variáveis da aplicação definidas pelo usuário estão
    # armazenadas no objeto da classe NameSpace
    # required_application_params então, como antes, a função getattr
    # gerará uma exceção "KeyError" se args[0] não existir na tupla.
    # Neste caso, o valor retornado por getattr será o caminho completo
    # do arquivo para o qual desejamos obter o tamanho, passado pelo
    # usuário. Geramos uma instância do objeto Path para poder acessar o
    # arquivo, e armazena a referência para essa instância em file_path.
    file_path = Path(getattr(required_application_params, args[0]))

    # Verificamos, usando a função is_file da classe Path, se o caminho
    # passado pelo o usuário é de um arquivo.
    if file_path.is_file():
      # Se o caminho for de um arquivo válido, ou seja, é realmente um
      # arquivo que existe no sistema de arquivos e pode ser acessado,
      # a função stat da classe Path é usada para retornar, em um
      # objeto da classe os.stat_result, as  propriedades do arquivo 
      # cujo caminho foi associado ao objeto referenciado por file_path. 
      # Um dos campos desse objeto é o st_size que armazena exatamente o 
      # tamanho do arquivo que desejamos. Logo, retornamos o valor desse
      # campo pois será o tamanho do arquivo. 
      return file_path.stat().st_size
    elif file_path.is_dir():
      # Se o caminho for um diretório, o usuário definiu incorretamente
      # o parâmetro da aplicação para o qual desejávamos obter o
      # tamanho do arquivo, pois este caminho deveria ser para um
      # arquivo. Neste caso, mostramos uma mensagem de erro com o
      # caminho completo do arquivo e retornamos None para indicar que
      # ocorreu um erro ao converter a variável da aplicação passada
      # pelo usuário.
      print(f"❌ Erro ao converter a variável {args[0]}! O caminho "
            f"{file_path.resolve()} é um diretório!")

      # Como não podemos obter o tamanho de um diretório, retornamos
      # None.
      return None
    elif file_path.exists():
      # Se o caminho não for um arquivo e nem um diretório, também o
      # usuário definiu incorretamente o parâmetro da aplicação para o
      # qual desejávamos obter o tamanho do arquivo, pois este caminho
      # referência um arquivo que somente pode ser um arquivo especial, 
      # pois a função exists retornou true e as funções is_file e is_dir
      # retornaram false. Neste caso, mostramos uma mensagem de erro com
      # o caminho completo do arquivo o retornamos None para indicar que
      # ocorreu um erro ao converter a variável da aplicação passada
      # pelo usuário.
      print(f"❌ Erro ao converter a variável {args[0]}! O caminho "
            f"{file_path.resolve()} é um arquivo especial do sistema "
            "operacional!")
      # Como não podemos obter o tamanho de um objeto do sistema de
      # arquivos com um tipo desconhecido ou que efetivamente não
      # existe, retornamos None.
      return None
    else:
      # Este caso é quando o caminho é inválido, também o usuário
      # definiu incorretamente o parâmetro da aplicação para o qual
      # desejávamos obter o tamanho do arquivo, pois este caminho não
      # existe. Neste caso, mostramos uma mensagem de erro com o caminho
      # completo do arquivo, e retornamos None.
      print(f"❌ Erro ao converter a variável {args[0]}! O caminho "
            f"{file_path.resolve()} é inválido, pois não existe ou o "
            "usuário não tem permissão para acessar o caminho!")

      # Como não podemos obter o tamanho de um objeto do sistema de
      # arquivos com um tipo desconhecido ou que efetivamente não
      # existe, retornamos None.
      return None

  def map_func(user_arg_name, *args):
    """
    Função que mapeia um conjunto de variáveis de entrada, passadas na
    tupla, que define o arquivo com a tabela csv com os mapeamentos e as
    variáveis de aplicação, definidas pelo usuário, usadas
    neste mapeamento e a variável que será gerada pelo mapeamento porque,
    ao contrário das outras operações, precisamos saber do nome da
    variável de destino para acessar a coluna correta com os valores do
    mapeamento dessa variável.

    Parâmetros:
      user_arg_name: Nome da variável que será mapeada, ou seja, para a 
                     qual iremos usar a tabela de mapeamento  para obter
                     o seu valor, de acordo com os valores
                     das variáveis de aplicação cujos nomes são
                     passados a partir do segundo elemento da tupla
                     args definida a seguir. O nome da variável
                     precisa ser fornecido para saber qual coluna da
                     tabela de mapeamento deveremos considerar.
      args (tuple): Tupla em que o primeiro elemento é o nome do
                    arquivo com a tabela com os mapeamentos das
                    variáveis da aplicação definidas pelo usuário nas
                    variáveis de aplicação efetivamente usadas ao
                    treinar os modelos, e as strings com os nomes das
                    variáveis de aplicação definidas pelo usuário
                    cujos valores serão usados ao fazer o mapeamento.

    Retorna: 
      int | float | None: O valor mapeado para a variável de
                          aplicação, efetivamente usada para treinar
                          os modelos, cujo nome foi dado em
                          user_arg_name, se nenhum erro ocorrer
                          durante o mapeamento. O tipo no caso de
                          não existirem erros dependerá do valor
                          definido para a variável user_arg_name na
                          tabela de mapeamento. Se algum erro
                          ocorrer durante o mapeamento, retorna
                          None.
    """
 
    # O primeiro elemento da tupla args é o nome do arquivo com a tabela
    # no formato CSV com os mapeamentos, para o qual a sua referência é
    # também armazenada na variável dataframe_map_file_name. O nome dado
    # no primeiro elemento é somente o nome do arquivo com a tabela,
    # sem o caminho do diretório com os arquivos de configuração das
    # aplicações.
    dataframe_map_file_name = args[0]

    # Como o primeiro elemento da tupla é somente o nome do arquivo com
    # a tabela precisamos obter o caminho completo para ler a tabela,
    # que será o caminho com os arquivos de configuração das aplicações
    # dado em application_configs_dir mais uma "/" mais o nome do
    # arquivo porque todos as tabelas de mapeamento estão nesse
    # diretório com os arquivos de configuração das aplicações.
    dataframe_map_full_path_name = (Path(application_configs_dir) 
                                    / dataframe_map_file_name)

    # Verifica se a chave com o nome do arquivo dataframe_map_file_name
    # existe no dicionário dataframe_map_dict.
    if dataframe_map_file_name in dataframe_map_dict.keys():
      # Se existe uma chave com o nome do arquivo armazenado em 
      # dataframe_map_file_name, então basta usarmos o dataframe dado 
      # pela referência desta chave ao fazer o mapeamento da variável
      # user_arg_name. A referência para o dataframe jpa lido é copiada
      # em df_map.
      df_map = dataframe_map_dict[dataframe_map_file_name]
    else:
      # Se a chave dataframe_map_file_name com o nome do arquivo com a
      # tabela de mapeamento não existir no dicionário 
      # dataframe_map_dict, usa a função read_csv do pandas para ler a
      # tabela no formato CSV e criar um objeto DataFrame do Pandas com
      # a tabela lida. Uma referência ao dataframe lido é colocada em
      # df_map.
      df_map = pd.read_csv(dataframe_map_full_path_name) 

      # TODO: Deixei esta depuração, habilitada pela variável de
      # ambiente SCRIPTS_DEBUG, para mostrar a tabela de mapeamento
      # lida. Podemos tirar todas as depurações no futuro. 
      # Imprime a tabela no formato CSV com os mapeamentos lida do
      # arquivo dataframe_map_file_name e convertida para um DataFrame
      # do Pandas, mostrando o nome do arquivo dataframe_map_file_name e
      # a tabela lida, usando a referência ao dataframe com a tabela
      # colocada em df_map. 
      if DEBUG_CODE:
        print(f"🐛 Tabela com o mapeamento {dataframe_map_file_name}:")
        print("\n", df_map.to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", 
              sep="")

      # Cria uma chave com o nome dataframe_map_file_name do arquivo com
      # a tabela de mapeamento lida e associa esta chave à referência ao
      # objeto, com o dataframe com a tabela lida, dada em df_map.
      dataframe_map_dict[dataframe_map_file_name] = df_map

    # Cria uma lista vazia a partir da qual será montada a condicional
    # para buscar, no dataframe com os mapeamentos dado em df_map, as
    # colunas com os valores das variáveis de aplicação definidas pelo
    # elemento sdo segundo (posição 1 de args) até o último elemento em
    # args. A condicional será uma string para procurar a linha correta,
    # com os valores das variáveis dadas a partir da segunda posição da
    # tupla, adequada para ser usada pela função query do Pandas, sendo
    # que cda elemento da lista será uma das condições a serem buscadas.
    list_search = []

    # Cria a parte da condicional para cada variável da aplicação dada a
    # partir do segundo elemento da tupla args.
    for user_option in args[1:]:
      # Obtém o valor associado a opção dada pelo elemento atual
      # avaliado, que deveria ser o nome de uma das variáveis em
      # required_application_params. Se nenhum erro ocorrer, criamos a
      # condição "user_option == valor", em que o valor é o valor para a
      # variável de aplicação, definida pelo usuário, dados pelo
      # atributo user_option do objeto da classe NameSpace 
      # required_application_params, retornado pela função getattr. Se o
      # nome da variável de aplicação não existir, getattr gerará uma
      # exceção KeyError. Depois de criada a string com a condição, ela
      # é adicionada a lista list_search com todas as condições que
      # devem ser verificadas (como estamos procurando as linhas das
      # variáveis de aplicação, definidas pelo usuário, dadas a partir
      # do segundo elemento da tupla args, existirá uma condição para
      # cada um desses elementos).
      list_search.append(
          f"{user_option}.astype('str') == "
          f"'{getattr(required_application_params, user_option)}'"
      )

    # Cria a string de condição, usando a operação join com a string 
    # " and ", implicando que a string final conterá todos os elementos
    # da lista list_search, que são cada uma das condições necessárias
    # para encontrar a linha correta com o mapeamento, pela operação
    # "and" que indicará na condição final que todas as condições
    # definidas pelas strings da lista list_search deverão ser
    # verdadeiras.
    str_search = ' and '.join(list_search)

    # Usa a função query do Pandas para descobrir a linha, que deverá
    # ser única do dataframe com os valores das variáveis de aplicação 
    # definidas a partir do segundo elemento da tupla args, sendo os
    # valores definidos pelo usuário para essas variáveis de aplicação
    # dados no objeto da classe NameSpace required_application_params. A
    # referência ao dataframe resultante da busca feita em query é 
    # armazenado em result_df.
    result_df = df_map.query(str_search).reset_index(drop=True)

    # Se o dataframe armazenado em result_df estiver vazio, então a
    # tabela de mapeamento não tem uma linha para mapear todos os
    # parâmetros da aplicação definidos a partir do segundo elemento da
    # tupla args, definidos no objeto required_application_params.
    if result_df.empty:
      # Se a busca não apresentou resultados, vamos criar uma mensagem
      # informando o problema de não ser possível fazer o mapeamento, o
      # que não deveria ocorrer. A não existência de um mapeamento
      # indica que a tabela com os mapeamentos está incompleta, e isso
      # precisa ser reportado ao suporte responsável pelo script de
      # otimização.

      # Lista com os erros que ocorreram, ou seja, os valores das
      # variáveis em args para os quais os valores, dados em
      # required_application_params, não existem na tabela de mapeamento,
      # o que impossibilitou o mapeamento de ser feito.
      list_erros = []

      # Vamos verificar para quais variáveis da aplicação cujos nomes
      # foram dados a partir do segundo elemento da tupla args, para
      # qual(is) dessa(s) variáveis não existe o valor da variável
      # definido, pelo usuário, na tupla required_application_params.
      for user_option in args[1:]:
        # Obtém o valor da variável de aplicação atualmente avaliada 
        # user_option a partir do objeto da classe NameSpace
        # required_application_params, usado a função getattr do Python.
        # Novamente, um nome errado irá gerar a exceção KeyErro que será
        # capturada e o erro reportado.
        option_value = getattr(required_application_params, user_option)

        # Verifica se o valor não está na coluna associada à variável
        # de aplicação com o nome user_options na tabela de mapeamentos
        # df_map, pois se o valor não existir, então a variável
        # user_option foi uma das responsáveis pela falha em encontrar
        # um mapeamento.
        if option_value not in df_map[user_option].values:
          # Adiciona a variável da aplicação que impediu o mapeamento,
          # junto com o valor dessa variável definido pelo usuário. 
          list_erros.append(f"{user_option} = {option_value}")

      # Imprime a lista com todas as variáveis. Separei a impressão de
      # acordo com o tamanho da lista para evitar usar (s), (es) ou
      # (ões) em todas as palavras da frase indicando o erro.
      if len(list_erros) == 1:    
        # Frase quando somente uma variável da aplicação impediu o
        # mapeamento.
        print(f"❌ Valor inválido dado para a opção: {list_erros[0]}")
      else:                
        # Frase quando mais de uma variável da aplicação impediu o
        # mapeamento.
        print("❌ Valores inválidos dados para as opções: "
              f"{', '.join(list_erros)}")
  
      # Como não podemos fazer o mapeamento devido à não existirem
      # mapeamentos para todas as variáveis de aplicação definidos pelo
      # usuário em required_application_params na tabela mapeamento,
      # retornamos None.
      mapped_value = None
    elif len(result_df) == 1:
      # Para o mapeamento ser correto, não deveria, na tabela de
      # mapeamentos, existir dois mapeamentos para um mesmo conjunto de
      # valores das variáveis da aplicação definidas em
      # required_application_params, considerando as variáveis deste
      # objeto definidas a partir do segundo elemento de args.
      mapped_value = result_df.loc[0, user_arg_name]  

      # Como encontramos um único mapeamento, retornamos o seu valor.
      return mapped_value
    else:
      # A tabela result_df tem mais de uma linha, o que significa que
      # temos mais de um possível mapeamento, o que não deveria ocorrer,
      # pois o mapeamento deve ser único. Neste caso, indicamos o erro
      # para o usuário, imprimindo o resultado que informa que existem
      # dois ou mais mapeamentos.
      print(f"❌ A tabela de mapeamento {dataframe_map_file_name} está "
            "definindo mais de um mapeamento para as variáveis da aplicação "
            "passados pelo usuário, como indicado na tabela a seguir")
      print("\n", result_df.to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", 
            sep="")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")

      # Como não podemos fazer o mapeamento devido à ambiguidade,
      # retornamos None.
      return None

  def function_func(user_arg_name, *args):
    """
    Função para executar uma função definida pelo administrador do 
    sistema, que será usada para converter um ou mais parâmetros da 
    aplicação definidos pelo usuário em um parâmetro da aplicação
    efetivamente usado ao treinar os modelos. A tupla, neste caso, terá
    como primeiro elemento o nome da função a ser executada, e os demais 
    elementos serão os nomes das variáveis de aplicação definidas pelo 
    usuário que serão passadas como parâmetros para a função.

    Parâmetros:
      user_arg_name: Nome da variável que será mapeada, ou seja,
                    para a qual iremos usar a tabela de mapeamento
                    para obter o seu valor, de acordo com os valores
                    das variáveis de aplicação cujos nomes são
                    passados a partir do segundo elemento da tupla
                    args definida a seguir. O nome da variável
                    precisa ser fornecido para saber qual coluna da
                    tabela de mapeamento deveremos considerar.
      args (tuple): Tupla em que o primeiro elemento é o nome da 
                    biblioteca (arquivo) com a função a ser executada, 
                    o segundo elemento é o nome da função a ser 
                    executada (importada da biblioteca), e os demais 
                    elementos são os nomes das variáveis de aplicação 
                    definidas pelo usuário, cujos valores serão passados
                    como parâmetros para a função.

    Retorna:
      int | float | str | None: O valor retornado pela função definida 
                                pelo usuário, que será usado como valor
                                do parâmetro da aplicação efetivamente 
                                usado ao treinar os modelos. Se algum 
                                erro ocorrer ao executar a função, 
                                retorna None.
    """

    # O primeiro elemento da tupla args é o nome da biblioteca (arquivo) 
    # com a função a ser executada.
    import_library_name = args[0]

    # O segundo elemento da tupla args é o nome da função a ser executada.
    function_name = args[1]
    
    # Os demais elementos da tupla args são os nomes das variáveis de 
    # aplicação definidas pelo usuário, cujos valores serão passados 
    # como parâmetros para a função.
    variable_names = args[2:] 

    # Define o nome da função no dicionário function_map_dict, que será 
    # a chave para armazenar o valor retornado pela função, que será 
    # usado como valor do parâmetro da aplicação efetivamente usado ao 
    # treinar os modelos.
    function_key = f"{import_library_name}.{function_name}"

    # Verifica se a chave function_key existe no dicionário 
    # function_map_dict.
    if function_key not in function_map_dict.keys():
      # Usa a função import_module do Python para importar dinamicamente a
      # biblioteca (arquivo) com o nome dado em import_library_name, que
      # deve estar no mesmo diretório do script de otimização, e retorna a
      # referência para a biblioteca importada, que é armazenada em
      # imported_library.
      imported_library = import_module(f"apps.{import_library_name}")

      # Usa a função getattr do Python para obter a referência para a 
      # função a ser executada, que está na biblioteca importada, e 
      # retorna a referência para a função, que é armazenada em function_
      # to_call.
      function_to_call = getattr(imported_library, function_name, None)

      if function_to_call is None:
        # Se a função não existir na biblioteca importada, então o
        # usuário definiu incorretamente a função a ser executada, e
        # precisamos informar o erro para o usuário, que deverá reportar
        # o erro ao suporte do script de otimização.
        print(f"❌ A função {function_name} não existe na biblioteca "
              f"{import_library_name}! Por favor, reporte este erro ao "
              "administrador do sistema!")
        raise ImportError(f"A função de conversão {function_name} não existe "
                          f"no módulo {imported_library}!", 
                          name=imported_library)
      else:
        # Chama a função a ser executada, passando como parâmetros os 
        # valores das variáveis de aplicação definidas pelo usuário, 
        # cujos nomes estão em args e cujos calores estão no objeto da 
        # classe NameSpace required_application_params, e retorna o 
        # dicionário com os parâmetros da aplicação efetivamente usados 
        # ao treinar os modelos, obtidos a partir dos parâmetros da
        # aplicação definidos pelos usuários armazenados em 
        # required_application_params
        converted_application_params = function_to_call(
          variable_names,
          required_application_params
        )

        # Salva o dicionário com os parâmetros da aplicação efetivamente 
        # usados ao treinar os modelos na entrada do dicionário 
        # function_map_dict, para que se a função fosse chamada 
        # novamente com os mesmos parâmetros, o valor retornado pela 
        # função seria obtido diretamente do dicionário 
        # function_map_dict, sem a necessidade de executar a função 
        # novamente, o que economiza tempo de execução do script de 
        # otimização.
        function_map_dict[function_key] = converted_application_params

    # Agora que existe uma entrada no dicionário function_map_dict com 
    # a chave function_key, e ela aponta para o dicionário com os 
    # parâmetros da aplicação efetivamente usados ao treinar os 
    # modelos, e que foram obtidos pela função. podemos retornar a 
    # função get do dicionário com o valor do parâmetro user_arg_name, 
    # que é o valor do parâmetro da aplicação efetivamente usado que
    # desejamos obter o valor. Se não existir o parâmetro no 
    # dicionário, retorna None. Por isso usamos a função get, que
    # permite retornar o valor da chave ou um valor default, None 
    # neste caso, se a chave n~;ao existir.
    return function_map_dict[function_key].get(user_arg_name, None)

  def invalid_func(operation_type):
    """
    Função para gerar um erro se o nome que identifica a conversão for 
    inválido. A função gera uam exceção KeyError para informar que
    existe um erro no arquivo de configuração da aplicação, pois a 
    operação de conversão não existe.

    Parâmetros:
      operation_type (str): Nome incorreto da operação de conversão.

    Retorna:
      Não tem retorno, acredito que não seja None devido à exceção ter
      sido gerada.
    """

    # Gera uma exceção para indicar que a operação de conversão é
    # inválida.
    raise KeyError(f"A operação de conversão {operation_type} é inválida!")

  # Agora vamos começar o código da função principal, que usará as
  # outras funções auxiliares definidas anteriormente

  # Dicionário com os DataFrames usados pela conversão "map" que faz um 
  # mapeamento, para garantir que eles sejam lidos uma única vez se
  # forem usados em mais de um mapeamento. Neste dicionário, cada chave
  # é o nome do arquivo que contém um dataframe usado para mapear um
  # conjunto de parâmetros da aplicação, definidos pelos usuários, nos
  # parâmetros da aplicação correspondentes usados ao fazer as predições
  # nos modelos. Um exemplo é o benchmark de teste NPB do NAS. Se não
  # fosse um benchmark, o usuário poderia fornecer um das aplicações do
  # benchmark consideradas ao treinar os modelos, ou seja, bt-mz, lu-mz
  # e sp-mz, e uma das classes usadas ao treinar os modelos, A, B, C ou
  # D. Neste caso, o dataframe mapeará cada combinação de benchmark e
  # classe nos parâmetros relevantes sobre as aplicações e que foram
  # considerados ao treinar os modelos, Zone X, Zone Y, Iterations, 
  # Grid X, Grid Y e Grid Z, como mostrado na tabela do nosso artigo
  # estendido do SSCAD.
  dataframe_map_dict = {}

  # Dicionário com os resultados das funções usadas pela conversão 
  # "function" que gera os parâmetros da aplicação, para garantir que 
  # a função seja executada somente uma vez se  for usadas em mais de um 
  # mapeamento. Neste dicionário, cada chave é composto pelo nome da
  # função, que será chamada para gerar o valor do parâmetro da 
  # aplicação. Um exemplo é o GROMACS, que tem uma função que gera o 
  # valor dos parâmetros da aplicação usados a partir do arquivo no
  # formato tpr usado pela simulação.
  function_map_dict = {}

  # Usamos o block try-except para capturar eventuais erros, como um
  # arquivo inexistente ou uma chave inválida, que possam ser gerados
  # por um possível erro no código. O código final nunca deveria gerar
  # esses erros, pois isso indicaria um erro no código do script de
  # otimização, já que possíveis erros do usuário nos valores dos
  # parâmetros da aplicação que ele definiu deveriam ser detectados
  # pelas funções de conversão cujos códigos foram descritos
  # anteriormente. Todos os erros, se ocorrerem, são reportados
  # informando aos usuários para entrarem em contado com o suporte
  # repassando a mensagem de erro gerada.
  try:
    # Cria o dicionário que armazenará as variáveis de aplicação
    # mapeadas a partir das variáveis de aplicações definidas pelo
    # usuário na lista com as conversões.
    converted_user_params = {}

    # Agora vamos tratar de cada uma das conversões dadas no dicionário 
    # conversions. Para isso, como conversions é um dicionário em que
    # cada chave é o nome da variável de aplicação a ser convertida a
    # partir da conversão cujos dados estão na tupla referenciada pela
    # chave, vamos então percorrer cada chave do dicionário, sendo a
    # chave para a qual faremos a conversão em cada passo armazenada em
    # variable.
    for variable in conversions:
      # Vamos agora fazer a conversão para a variável de aplicação
      # variable, usando um ou mais dos valores das variáveis da
      # aplicação definidas pelo usuário e dados na tupla conversions. 
      conversion_info = conversions[variable]

      # Como vimos na definição dessa função de conversão das variáveis
      # de aplicação, o primeiro elemento da tupla é a string que
      # identifica a conversão a ser feita, como indicado na descrição
      # no início da função.
      conversion_type = conversion_info[0]

      # Também como vimos na definição da função, os outros elementos da
      # tupla serão os parâmetros usados pela conversão definida por
      # conversion_type.
      conversion_args = conversion_info[1:]

      # Dicionário auxiliar usado para executar as funções de conversão,
      # sendo que a função partial do Python é usada para executar a
      # função quando não desejamos invocar a função no momento da sua
      # definição, no caso, da associação da função à chave que
      # identifica a conversão. Isso foi feito para facilitar a adição
      # de novas funções de conversão que sejam necessárias no futuro,
      # sem necessitar o uso de uma sequência if-elif-...-elif-else que
      # dependeria de quantas conversões existem, ou do uso da nova
      # estrutura match-case do Python que somente existe após a versão
      # 3.10 da linguagem. O dicionário é armazenado na variável
      # conversion_function_types.
      conversion_function_types = {
        'copy': partial(copy_func, *conversion_args),
        'filesize': partial(filesize_func, *conversion_args),
        'map':  partial(map_func, variable, *conversion_args),
        'function': partial(function_func, variable, *conversion_args),
        'invalid': partial(invalid_func, conversion_type)
      }

      # Como cada chave do dicionário conversion_function_types associa 
      # o nome da conversão a uma função a ser executada, então usamos a
      # chave conversion_type, com o nome da conversão, para executar a
      # função correta de conversão. Note que após acessar o diretório,
      # usamos os parênteses de chamada de uma função sem parâmetros.
      # Este é o modo de chamar uma função definida pelo partial quando
      # não são necessários parâmetros adicionais além dos definidos
      # quando o partial foi usado. O valor retornado pela conversão
      # correta é armazenado em converted_value. Note que uma conversão
      # inexistente, que seria um erro no arquivo de configuração da
      # aplicação para a qual o usuário deseja otimizar, irá gerar uma
      # exceção KeyErro que será capturada e o erro reportado ao
      # usuário, recomendando que ele entre em contato com o suporte
      # responsável pelo script. Se a conversão não existir, usa a
      # função invalid_func que gera uma exceção.
      converted_value = conversion_function_types.get(
        conversion_type, conversion_function_types['invalid'])()

      # Se a função de conversão retornar none para uma das variáveis de
      # aplicação a serem convertidas, paramos o processo de conversão e 
      # retornamos None.
      # TODO: Talvez possamos postergar isso até retornar o dicionário 
      # converted_user_params e fazer as verificações quando o 
      # dicionário for retornado, pois isso permitiria descobrir mais de
      # um erro cometido pelo usuário.
      if converted_value is None:
        # Se a conversão atual não pode ser feita devido a existência de
        # erros, retorna None ao invés do dicionário
        # converted_user_params com as variáveis de aplicação e seus
        # valores convertidos.
        print(f"Entrei aqui variable = {variable}!")
        print(f"Entrei aqui converted_value = {converted_value}!")
        return None
      
      # Como a conversão para a variável de aplicação variable foi feita
      # com sucesso, armazena o valor converted_value desta conversão no
      # dicionário converted_user_params.
      converted_user_params[variable] = converted_value

    # Como todas as conversões foram feitas com sucesso, retorna o
    # dicionário converted_user_params com cada variável de aplicação e
    # o seu valor convertido.
    return converted_user_params

  # Um dos arquivos usados na conversão não foi encontrado. Esta exceção
  # deveria somente ocorrer ao ler uma das tabelas de mapeamento, pois a
  # conversão que retorna o tamanho do arquivo verifica se ele existe.
  except FileNotFoundError as e:
    print(f"❌ O arquivo {e.filename} nao foi encontrado.")
    print("❌ Por favor, avise o erro ao administrador do sistema o erro: "
          f"{e.strerror}!")

    # Como ocorreu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None
  # Não foi possível acessar um dos arquivos, devido a um erro de
  # permissão de acesso ao arquivo.
  except PermissionError as e:
    print(f"❌ Erro de permissão ao acessar o arquivo {e.filename}.")
    print("❌ Por favor, avise o erro ao administrador do sistema o erro: "
          f"{e.error}.")

    # Como ocorreu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None
  # Não foi possível acessar um dos arquivos, devido a um erro de
  # leitura ao acessar o arquivo.
  except IOError as e:
    print(f"❌ Erro de I/O ao ler o arquivo {e.filename}!")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None

  # Ocorreu um erro ao acessar uma chave de um dicionario ou um campo de
  # um objeto. Este erro não deveria ocorrer, e indica um erro no código
  # do script de otimização ou no arquivo de configuração da aplicação
  # que o usuário está tentando otimizar.
  except KeyError as e:
    print(f"❌ Erro interno ao processar o valor da opção {e.args}.")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como oo[correu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None

  # Ocorreu um erro ao importar uma função de conversão.
  except ImportError as e:
    print("❌ Erro ao gerar os parâmetros da aplicação para as predições, uma "
          f"classe não existe no módulo {e.name}!")
    print(f"❌ Mensagem de erro: {str(e)}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como oo[correu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None

  # Ocorreu um erro ao importar um dos modelos.
  except ModuleNotFoundError as e:
    print("❌ Erro ao gerar os parâmetros da aplicação para as predições, uma "
          f"biblioteca {e.name} errada foi usada")
    print(f"❌ Mensagem de erro: {str(e)}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como oo[correu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None

  except Exception as e:
    print("❌ Erro desconhecido ao processar o valor da opção "
          f"{', '.join(e.args)}")
    print(f"❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu una exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None

def generate_submission_script(template_file_path, template_params):
  """
  Função para gerar o script de submissão para uma aplicação, a partir
  de um arquivo de template para a aplicação, definido pelo caminho
  template_file_path, utilizando os recursos definidos pelas valores das
  variáveis de configuração da melhor sugestão de configuração obtida
  pelo script de otimização, o tempo estimado de execução e a partição a
  ser usada para a submissão do job, que será definida a partir do tempo
  de execução e das sugestões de configuração, o uso máximo de memória e
  se a execução é ou não exclusiva. Também são passados todos os 
  parâmetros da aplicação definidos pelo usuário, que serão passados
  para o script de submissão como parâmetros da aplicação, e o nome do 
  job, que será usado para identificar o job submetido, como foi 
  definido pelo usuário na linha de comando do script de otimização. 
  A função retorna este script de submissão em uma string com o script
  de submissão.

  Parâmetros:
    template_file_path (Path): Caminho completo do arquivo de template
                               do script de submissão para a aplicação a 
                               ser otimizada, que será usado para
                               gerar o script de submissão final.
    template_params (dict): Dicionário com as variáveis de configuração
                            da melhor sugestão de configuração obtida
                            pelo script de otimização, o tempo estimado
                            de execução e a partição a ser usada para a
                            submissão do job, o nome do job e todos os
                            parâmetros da aplicação definidos pelo 
                            usuário.

  Retorna:
    str: String com o script de submissão gerado a partir do arquivo de
         template e das variáveis de configuração da melhor sugestão de
         configuração obtida pelo script de otimização, o tempo estimado
         de execução, a partição a ser usada para a submissão do job, o
         uso máximo de memória, se a execução é ou não exclusiva, e o
         nome do job e todos os parâmetros da aplicação definidos pelo
         usuário.
  """

  def format_size(size_in_bytes):
    """
    Função para formatar o tamanho de um arquivo em bytes para uma
    string com o tamanho em uma unidade mais legível, como K, M, G, T ou
    P. A função recebe o tamanho em bytes e retorna uma string com o
    tamanho formatado, arredondado para cima e com a unidade apropriada.

    Parâmetros:
      size_in_bytes (int): Tamanho do arquivo em bytes.

    Retorna:
      str: String com o tamanho do arquivo formatado, arredondado para
           cima, e com a unidade apropriada (B, K, M, G, T ou P
    """

    # Definimos a lista de labels para as unidades de medida, sendo B 
    # para bytes, K para kilobytes, M para megabytes, G para gigabytes, 
    # T para terabytes e P para petabytes. 
    labels = ['B', 'K', 'M', 'G', 'T', 'P']

    # Inicializamos o índice do label em 0, que corresponde a bytes.
    label_index = 0

    # Enquanto o tamanho em bytes for maior ou igual a 1024 e o índice
    # do label for menor que o tamanho da lista de labels menos 1, 
    # dividimos o tamanho em bytes por 1024 e incrementamos o índice do
    # label. Isso nos permite encontrar a unidade de medida apropriada
    # para o tamanho do arquivo, até o limite de petabytes, em que
    # paramos de dividir o tamanho em bytes por 1024.=, implicando que
    # para o sufixo P, podemos ter um tamanho maior que 1024 antes do
    # sufixo.
    while size_in_bytes >= 1024 and label_index < len(labels) - 1:
      # Dividimos o tamanho em bytes por 1024 para converter para a
      # próxima unidade de medida.
      size_in_bytes = size_in_bytes / 1024.0

      # Incrementamos o índice do label para usar a próxima unidade de
      # medida na lista de labels.
      label_index += 1

    # Retorna o tamanho formatado como uma string, arredondado para
    # cima e com a unidade apropriada.
    return f"{np.ceil(size_in_bytes):.0f}{labels[label_index]}"
  
  def format_time(time_in_seconds):
    """
    Função para formatar o tempo em segundos para uma string no formato
    "HH:MM:SS", se o número de dias for zero (ou seja, time_in_seconds é
    menor do que 86400 segundos), ou no formato "D-HH:MM:SS" em caso 
    contrário, sendo D o número de dias, HH o número de horas, MM o 
    número de minutos e SS o número de segundos.

    Parâmetros:
      time_in_seconds (int): Tempo em segundos. 

    Retorna:
      str: String com o tempo formatado no formato "HH:MM:SS" se o
           número de segundos for menor que 86400, ou no formato 
           "D-HH:MM:SS", em caso contrário, sendo  D o número de dias, 
           HH o número de horas, MM o número de minutos e SS o número de
           segundos.
    """

    # Calcula o número de dias, que será igual ao número de segundos 
    # dividido por 86400, que é o número de segundos em um dia. O 
    # operador // é usado para fazer a divisão inteira, que permite 
    # obter o número de dias sem considerar os segundos restantes em um
    # dia não completo. 
    days = time_in_seconds // 86400

    # Calcula o número de horas, que será igual ao número de segundos
    # restantes após a divisão por 86400, dividido por 3600, que é
    # o número de segundos em uma hora. O operador % é usado para obter
    # o número de segundos restantes após a divisão por 86400, e o 
    # operador // é usado para fazer a divisão inteira, que permite 
    # obter o número de horas sem considerar os segundos restantes em 
    # uma hora não completa.
    hours = (time_in_seconds % 86400) // 3600

    # Calcula o número de minutos, que será igual ao número de segundos
    # restantes após a divisão por 3600, dividido por 60, que é o
    # número de segundos em um minuto. O operador % é usado para obter
    # o número de segundos restantes após a divisão por 3600, e o
    # operador // é usado para fazer a divisão inteira, que permite
    # obter o número de minutos sem considerar os segundos restantes em
    # um minuto não completo.
    minutes = ((time_in_seconds % 86400) % 3600) // 60

    # Calcula o número de segundos restantes após a divisão por 60, que
    # é o número de segundos em um minuto. O operador % é usado para
    # obter o número de segundos restantes após a divisão por 60.
    seconds = time_in_seconds % 60

    # Monta a string com o tempo formatado, que inicialmente será 
    # composta por "D-" se o número de dias, armazenado na variável
    # days, for maior que zero, ou uma string vazia em caso contrário, 
    # pois o formato usado pelo SLURM não exige o número de dias se ele
    # for zero.
    prefix = f"{days}-" if days > 0 else ""

    # Retorna a string com o tempo formatado no formato "HH:MM:SS" se o
    # número de segundos for menor que 86400, ou no formato 
    # "D-HH:MM:SS", em caso contrário, utilizando o prefixo de dias
    # armazenado na variável prefix, e formatando os números de horas, 
    # minutos e segundos com dois dígitos, usando o operador de 
    # formatação de strings do Python, que permite preencher com zeros 
    # à esquerda se necessário (o operador :02 indica que o número 
    # deve ter pelo menos dois dígitos, e se tiver menos, será 
    # preenchido com zeros à esquerda).
    return f"{prefix}{hours:02}:{minutes:02}:{seconds:02}"
          
  # Salva em uma string o conteúdo do arquivo de template para o script
  # de submissão da aplicação, definido pelo caminho 
  # template_file_path.
  template_content = template_file_path.read_text(encoding="utf-8")

  # Agora vamos substituir os campos do template pelos parâmetros de
  # configuração do script de submissão definidos no dicionário 
  # template_params, que contém os parâmetros da melhor sugestão de 
  # configuração, o tempo estimado de execução, a partição a ser usada
  # para a submissão do job, o nome do job e todos os parâmetros da 
  # aplicação definidos pelo usuário. 

  # Para alterar o número de nós, primeiramente verificamos se existe a
  # chave 'nodes' no dicionário associado à chave 'suggestion_params' 
  # dentro do dicionário template_params. Se a chave existir, usamos o 
  # valor associado a ela; caso contrário, usamos o valor padrão 1. 
  # Isso é feito usando o método get do dicionário, que retorna o valor 
  # associado à chave se ela existir, ou um valor padrão se não existir,
  # que neste caso será 1.
  number_of_nodes = template_params['suggestion_params'].get('nodes', 1)

  # Altera o campo número de nós no conteúdo do template, substituindo a
  # string "<<number_of_nodes>>" pelo valor de number_of_nodes, que foi
  # obtido como descrito anteriormente, usando o método replace da 
  # classe str.
  template_content = template_content.replace(
    "<<number_of_nodes>>", 
    f"{number_of_nodes}"
  )

  # Para alterar o número de processos por nó, primeiramente verificamos
  # se existe a chave 'process' no dicionário associado à chave 
  # 'suggestion_params'  dentro do dicionário template_params. Se a 
  # chave existir, usamos o valor associado a ela; caso contrário, 
  # usamos o valor padrão 1. Isso novamente é feito usando o método get 
  # do dicionário, usando o valor padrão 1 caso a chave não exista.
  number_of_process = template_params['suggestion_params'].get('process', 1)

  # Altera o campo número de processos no conteúdo do template, 
  # substituindo a string "<<number_of_process_per_node>>" pelo valor de 
  # number_of_process, que foi obtido como descrito anteriormente, 
  # usando o método replace da classe str.
  template_content = template_content.replace(
    "<<number_of_process_per_node>>", 
    f"{number_of_process}"
  )

  # Altera o campo número de tarefas, substituindo a string 
  # "<<total_tasks>>" pelo produto do número de nós, armazenado em 
  # number_of_nodes, e o número de processos por nó, armazenado em
  # number_of_process, usando o método replace da classe str.
  template_content = template_content.replace(
    "<<total_tasks>>",
    f"{(number_of_nodes * number_of_process)}"
  )

  # Para alterar o número de gpus por nó, primeiramente verificamos
  # se existe a chave 'gpus' no dicionário associado à chave 
  # 'suggestion_params'  dentro do dicionário template_params. Se a 
  # chave existir, usamos o valor associado a ela; caso contrário, 
  # não fazemos uma alteração no arquivo de template porque o uso de
  # GPUs não é obrigatório. Para fazer isso, usamos o método get do 
  # do dicionário, usando o valor padrão None caso a chave não exista.
  number_of_gpus = template_params['suggestion_params'].get('gpus', None)

  # Ao contrário das outras configurações, as configurações de uso das 
  # GPUs somente são definidas se a chave 'gpus' existir no dicionário
  # 'suggestion_params'.
  if number_of_gpus is not None:
    # Como o uso de GPUs foi definido, altera o campo número de GPUs no 
    # conteúdo do template, substituindo a string 
    # "<<number_of_gpus_per_node>>" pelo valor de number_of_gpus, que
    # foi obtido como descrito anteriormente, usando o método replace da
    # classe str.
    template_content = template_content.replace(
      "<<number_of_gpus_per_node>>", 
      f"{number_of_gpus}"
    )

    # Altera o campo número de gpus, substituindo a string 
    # "<<total_gpus>>" pelo produto do número de nós, armazenado em 
    # number_of_nodes, e o número de gpus por nó, armazenado em
    # number_of_gpus, usando o método replace da classe str.
    template_content = template_content.replace(
      "<<total_gpus>>",
      f"{(number_of_nodes * number_of_gpus)}"
    )

  # Para alterar o número de threads por processo, primeiramente
  # verificamos se existe a chave 'threads' no dicionário associado à 
  # chave 'suggestion_params'  dentro do dicionário template_params.
  # Se a chave existir, usamos o valor associado a ela; caso contrário, 
  # usamos o valor padrão 1. Isso novamente é feito usando o método get 
  # do dicionário, usando o valor padrão 1 caso a chave não exista.
  number_of_threads = template_params['suggestion_params'].get('threads', 1)

  # Altera o campo número de nós threads conteúdo do template, 
  # substituindo a string "<<threads_per_process>>" pelo valor de 
  # number_of_threads, que foi obtido como descrito anteriormente, 
  # usando o método replace da classe str.
  template_content = template_content.replace(
    "<<threads_per_process>>", 
    f"{number_of_threads}"
  )

  # Altera o campo nome do job, fornecido pelo usuário na linha de 
  # comando do script de otimização, substituindo a
  # string "<<job_name>>" pelo valor de  da chave 'job_name' do 
  # dicionário template_params, que armazena este nome do job,usando o 
  # método replace da classe str.
  template_content = template_content.replace(
    "<<job_name>>",
    template_params['job_name']
  )

  # Altera o campo com os parâmetros da aplicação, fornecidos pelo
  # usuário na linha de comando do script de otimização, substituindo a
  # string "<<application_params>>" pelo valor de  da chave 
  # 'application_params' do dicionário template_params, que armazena 
  # estes parâmetros da aplicação em uma lista. Como os parâmetros da 
  # aplicação são passados como uma lista de strings, e precisamos 
  # juntar essas strings em uma única string, separadas por espaços, 
  # então usamos o método join da classe str para criar uma string com 
  # todos os parâmetros da aplicação separados por espaços.
  template_content = template_content.replace(
    "<<application_params>>", 
    ' '.join(template_params['application_params'])
  )
  
  # Altera o campo com a partição a ser usada para a submissão do job,
  # obtida a partir do tempo estimado de execução e das sugestões de
  # configuração, substituindo a string "<<partition>>" pelo valor de
  # da chave 'partition' do dicionário template_params, que armazena a
  # partição a ser usada para a submissão do job, usando o método
  # replace da classe str.
  template_content = template_content.replace(
    "<<partition>>",
    f"{template_params['partition']}"
  )

  # Altera o campo com o tempo máximo de execução, obtido a partir do 
  # tempo estimado de execução e das sugestões de configuração. Como o
  # tempo máximo de execução é dado em segundos, precisamos formatá-lo
  # para o formato "D-HH:MM:SS" ou "HH:MM:SS", dependendo do número de 
  # dias, usando a função format_time definida anteriormente. A
  # alteração é feita substituindo a string "<<max_time>>" pelo valor
  # formatado do tempo máximo de execução obtido pela função 
  # format_time, usando o método replace da classe str.
  template_content = template_content.replace(
    "<<max_time>>", 
    f"{format_time(template_params['max_time'])}"
  )

  # Altera o tipo de execução do script de submissão, que pode ser 
  # compartilhada (--oversubscribe) ou exclusiva (--exclusive), 
  # dependendo do valor da chave 'exclusive' do dicionário 
  # template_params, que foi definida de acordo com o esquema da
  # partição escolhida. Se o valor for True, a execução será exclusiva; 
  # caso contrário, será compartilhada. A alteração é feita substituindo
  # a string "<<execution_type>>" pelo valor apropriado, usando o método
  # replace da classe str.
  template_content = template_content.replace(
    "<<execution_type>>", 
    "exclusive" if template_params['exclusive'] else "oversubscribe"
  )

  # Altera o campo uso máximo de memória, obtido a partir do valor da
  # chave 'max_memory' do dicionário template_params, que armazena o
  # valor máximo de memória a ser usado para a submissão do job, também 
  # obtido a partir do esquema da partição escolhida. Como o valor de 
  # memória é dado em kilobytes no arquivo de configuração da aplicação, 
  # precisamos formatá-lo para uma unidade mais legível, como K, M, G, T
  # ou P, usando a função format_size definida anteriormente, 
  # multiplicando o valor por 1024 para convertê-lo para bytes antes de
  # chamar a função format_size, pois a função espera que o tamanho 
  # esteja em bytes. A alteração é feita substituindo a string 
  # "<<max_memory>>" pelo valor formatado obtido pela função
  # format_size, usando o método replace da classe str. 
  template_content = template_content.replace(
    "<<max_memory>>", 
    f"{format_size(template_params['max_memory'] * 1024)}"
  )

  # Retorna o conteúdo do script de submissão gerado a partir do arquivo
  # de template, como descrito anteriormente, em uma string do Python.
  return template_content

# Script de monitoração: Iria, de tempos em tempos, para cada aplicação,
# pegar cada coluna JobID e verificar se o job já terminou e, em caso,
# positivo, adicionar as informações relevantes obtidas pelo sacct aos
# dados do job.

def submission_log(application_config, system_config, suggestion, 
                   template_params, required_application_params,  
                   user_application_params, application_args, job_id):
  """
  Função para gerar o log de submissão do trabalho para a aplicação, 
  quando esse trabalho for automaticamente submetido pelo usuário, pois
  os dados do trabalho submetido, como por exemplo o tempo de execução o
  consumo de energia, e o EDP, serão usados como novos dados de
  execuções reais para treinamentos futuros dos modelos. Para cada 
  aplicação que pode ser otimizada pelo script de otimização e para a
  qual um usuário usou o script para otimizá-la será salvo, no log desta
  aplicação, um arquivo no formato .csv com as linhas com cada execução
  da aplicação otimizada e as colunas as informações referentes às
  variáveis relacionadas à execução da aplicação. As informações salvas
  serão às relacionadas a própria submissão do trabalho, como no nome do
  trabalho, a partição usada, o tempo máximo de execução nesta partição,
  o uso máximo de memória, se o trabalho deve ou não ser executado de
  modo exclusivo, as variáveis relacionadas à melhor sugestão de
  configuração (por exemplo, número de nós, processos por nó e threads
  por processo) que terão os mesmos nomes usados ao treinar o modelo da
  aplicação, às variáveis da aplicação definidas pelo usuário ao
  otimizar a execução da aplicação, as variáveis que foram obtidas pelas
  conversões das variáveis de aplicação que foram fornecidas pelo
  usuário e que são efetivamente usadas ao treinar o modelo da
  aplicação, o tempo de execução estimado ao executar a aplicação usando
  os parâmetros da aplicação convertidos e a melhor sugestão de
  configuração, e o valor mínimo da variável alvo (no nossos estudos, a
  EDP) usada pelo modelo auxiliar ao escolher a melhor sugestão de
  configuração, o identificador do trabalho, que será usado
  posteriormente para obter as informações referentes à execução deste
  trabalho e necessárias para treinar o modelo considerando as 
  informações obtidas pela execução desse trabalho, e todos os 
  parâmetros da aplicação passados pelo usuário, incluindo os usados
  para obter os parâmetros convertidos e efetivamente usados ao treinar
  os modelos.

  Parâmetros:
    application_config (dict): Dicionário com as configurações gerais da
                               aplicação que está sendo otimizada pelo
                               script. Vamos usar a chave 'name' nas 
                               possíveis mensagens de erro e o
                               dicionário referenciado pela chave 'user'
                               para obter as informações sobre as 
                               varáveis alvo do modelo, com o objetivo
                               de criar colunas com nomes que facilitem
                               a identificação dessas variáveis alvo.
    system_config (dict): Dicionário com as configurações gerais
                          relacionadas aos scripts de otimização e de
                          treinamento. No caso da função, iremos usar
                          chave 'logs_path' com o nome do diretório em
                          que os logs são armazenados.  
    suggestion (dict): Dicionário com as informações referentes à melhor
                       sugestão de configuração. Vamos usar a chave 
                       'suggestion' com os valores das variáveis de
                       configuração da melhor sugestão de configuração,
                       a chave 'time' com o tempo de execução estimado
                       para a melhor sugestão, e a chave 
                       'y_pred_minimum' com o melhor valor da variável
                       alvo usado ao escolher a melhor sugestão de
                       configuração, que foi o valor predito
                       considerando essa sugestão. 
    template_params (dict): Dados referentes ao script de submissão não
                            relacionados as variáveis de configuração,
                            ou seja, o tempo máximo de execução, o uso
                            máximo de memória, se o trabalho é ou não
                            exclusivo, e a partição usada.
    required_application_params (NameSpace): Objeto da classe NameSpace
                                             retornado pela função
                                             parser do objeto da classe 
                                            argparse.ArgumentParser com
                                            os parâmetros da aplicação
                                            que o usuário precisa 
                                            necessariamente fornecer
                                            para ser possível otimizar a
                                            aplicação.
    user_application_params (dict): Dicionário com os parâmetros da
                                    aplicação obtidos por conversões a
                                    partir dos parâmetros obrigatórios
                                    da aplicação fornecidos pelo usuário
                                    e passados no objeto
                                    required_application_params.  
    application_args list[str]: Lista com todos os parâmetros da 
                                aplicação passados pelo usuário. A lista
                                não inclui o nome da aplicação.
    job_id (int): Identificador do trabalho submetido ao SLURM pelo 
                  programa de submissão, por exemplo, o sbatch.


    Retorna:
      bool: True se o arquivo de log foi atualizado com sucesso, ou 
            False se algum erro ocorreu ao criar (o primeiro log da
            aplicação) ou acessar o arquivo de log.    
  """

  # Armazena uma referência para o nome da aplicação atualmente sendo
  # otimizada pelo usuário na variável application_name.
  application_name = application_config['name']

  # Armazena uma referência para os parâmetros usados ao treinar os
  # modelos, com o objetivo de definir o correto nome das colunas com
  # o tempo de execução predito para a melhor sugestão de configuração e
  # o valor mínimo da variável alvo predita pelo modelo auxiliar usado
  # para escolher a melhor sugestão (lembrando que, no nosso estudo, a
  # variável do modelo auxiliar é a EDP e a do modelo de predição do
  # tempo é a ElapsedRaw).
  estimated_parameters = application_config["estimated_parameters"]

  # Primeiramente copiamos todos os campos do dicionário 
  # template_params, usados para gerar o script de submissão,
  # com exceção do campo 'application_params' e do campo 
  # 'suggestion_params', pois precisamos usar os parâmetros da
  # aplicação e da sugestão de configuração, pois esses são os
  # nomes usados ao treinar os modelos. Também removemos o
  # campo 'application_name', pois existe um arquivo de log
  # diferente para cada aplicação. 
  logs_params = {
      k: v
      for k, v in template_params.items()
      if k not in [
        'application_params', 'suggestion_params'
      ]
  }            

  # Adiciona ao dicionário logs_params os parâmetros da 
  # melhor sugestão de configuração.
  logs_params.update(suggestion['Suggestion'])

  # Adiciona ao dicionário logs_params os parâmetros da
  # aplicação definidos pelo usuário.
  logs_params.update(vars(required_application_params))

  # Agora adicionamos os parâmetros da aplicação convertidos,
  # que são os parâmetros usados pelos treinamentos ao
  # construir o preditor de aplicação e por este preditor ao
  # escolher a melhor sugestão de configuração.
  logs_params.update(user_application_params)

  # Adiciona ao dicionário logs_params o tempo predito para a
  # sugestão de configuração.
  if 'Time' in suggestion.keys():
    logs_params[
      f'predicted {estimated_parameters["time"]}'
    ] = suggestion['Time']

  # Adiciona ao dicionário logs_params o menor valor predito
  # para variável alvo usada pelo modelo auxiliar ao fazer as
  # predições (nos testes atuais, estamos usando o EDP).
  logs_params[
    f'predicted {estimated_parameters["suggestion"]}'
  ] = suggestion['y_pred_minimum']

  # Por fim, adicionamos o ID do job submetido ao dicionário
  # logs_params.
  logs_params['JobID'] = job_id

  # Adicionamos uma coluna com todos os parâmetros da aplicação passados
  # pelo usuário.
  logs_params['Application Params'] = ', '.join(application_args)

  # Define as colunas do DataFrame que será usado para armazenar os logs
  # das submissões feitas para a aplicação, que serão salvos em um
  # arquivo .csv. As colunas serão as chaves do dicionário log_params,
  # que contém os parâmetros da sugestão de configuração, o tempo
  # estimado de execução, a partição a ser usada para a submissão do
  # job, o nome do job e todos os parâmetros da aplicação definidos
  # pelo usuário, os parâmetros da aplicação após as conversões feitas
  # pelo script de otimização, o menor valor predito para a variável
  # alvo de otimização, o menor valor predito para a variável alvo
  # usada pelo modelo auxiliar para escolher a melhor sugestão de 
  # configuração.
  logs_columns = list(logs_params.keys())

  # Define o nome do arquivo em que serão armazenados os logs das
  # submissões feitas para a aplicação cujas configurações estão em
  # application_args.
  try:
    log_filepath = (BASE_FILES_PATH / Path(system_config['logs_path']) 
                    / f"{application_config['user']['log_file']}")
    if log_filepath.is_file():
      # O arquivo com os logs de otimização dos usuários para a
      # aplicação a ser otimizada existe, e acessível e é um arquivo.
      # Logo, vamos ler o arquivo para um Dataframe para depois
      # atualizá-lo com os dados do trabalho submetido para a aplicação
      # otimizada.
      logs_df = pd.read_csv(log_filepath, sep='|', usecols=logs_columns)

      # Como já existe um dataframe com os logs, vamos atualizá-lo com
      # os dados do trabalho submetido para a aplicação otimizada, que
      # estão em log_params.
      logs_df = pd.concat([logs_df, pd.DataFrame(logs_params, 
                                                 index=[0])])
      # Recria os índices do dataframe com os logs.
      logs_df = logs_df.reset_index(drop=True)

    elif log_filepath.is_dir():
      # Se o caminho for um diretório, 
      print("❌ Erro ao ler o arquivo com os logs para a aplicação "
            f"{application_name}! O caminho {log_filepath.resolve()} é um "
            "diretório!")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")

      # Como o caminho do arquivo de log aponta na verdade para um
      # diretório, o que não deveria ocorrer, então retornamos False.
      return False

    elif log_filepath.exists():
      # Se o caminho nao for um arquivo e nem um diretório, 
      print("❌ Erro ao ler o arquivo com os logs para a aplicação "
            f"{application_name}! O caminho {log_filepath.resolve()} é um "
            "arquivo especial do sistema operacional!")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")

      # Como o caminho do arquivo de log aponta na verdade para um
      # objeto que não é um arquivo e nem um diretório, o que não 
      # deveria ocorrer, então retornamos False.
      return False

    else:
      # Este caso é quando o caminho é inválido, vamos partir da suposição
      # de que o arquivo não existe, significando que este pode ser o
      # primeiro trabalho submetido para a aplicação depois dela ser
      # disponibilizada para ser otimizada pelo script. Logo, deveremos
      # criar um dataframe vazio com as colunas definidas em
      # logs_columns.
      logs_df = pd.DataFrame(logs_params, index=[0])
    
    # Se a verbosidade estiver habilitada, imprime o dataframe 
    # atualizado com os logs da aplicação para a otimização que foi 
    # feita (a última linha da tabela), e as outras otimizações 
    # anteriores, se existirem. Esta variável deve ser setada, na função
    # de otimização, pela variável de ambiente para depuração do código,
    # pois não tem sentido o usuário ver este dataframe.
    if DEBUG_CODE:
      print("🐛 Dataframe com os logs das otimizações feitas pelo script de "
            f"otimização para a aplicação {application_name}:")
      print("\n", logs_df.to_markdown(tablefmt="grid", floatfmt=".2f"), "\n", 
            sep="")
   
    # Salva o DataFrame atualizado com os logs das submissões feitas
    # para a aplicação otimizada em um arquivo .csv, que será criado se
    # ainda não existir, ou sobrescrito se já existir, usando o
    # método to_csv.
    logs_df.to_csv(log_filepath, sep='|', index=False, mode='w')

    # Como conseguimos atualizar o arquivo de log da aplicação com
    # sucesso, então retornamos True.
    return True
  
  except FileNotFoundError as e:
    print(f"❌ O arquivo {e.filename} nao foi encontrado.")
    print("❌ Por favor, avise o erro ao administrador do sistema o erro: "
          f"{e.strerror}!")

    # Como ocorreu uma exceção inesperada, retorna None ao invés do 
    # dicionário com os valores convertidos das variáveis de aplicação.
    return None

  # Não foi possível acessar um dos arquivos, devido a um erro de
  # permissão de acesso ao arquivo.
  except PermissionError as e:
    print(f"❌ Erro de permissão ao acessar o arquivo {e.filename}.")
    print("❌ Por favor, avise o erro ao administrador do sistema o erro: "
          f"{e.error}.")
    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao tentar gerar o log de submissão do trabalho para a
    # aplicação do usuário otimizada pelo script de otimização..
    return False

  # Não foi possível acessar um dos arquivos, devido a um erro de
  # leitura ao acessar o arquivo.
  except IOError as e:
    print(f"❌ Erro de I/O ao ler o arquivo {e.filename}!")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao tentar gerar o log de submissão do trabalho para a
    # aplicação do usuário otimizada pelo script de otimização..
    return False

  # Devido a um erro no código, foi tentado o acesso de um campo de um
  # objeto referenciado por uma chave inexistente.
  except KeyError as e:
    if application_name is None:
      print("❌ Erro ao processar uma das estruturas indexadas por chave, a "
            f"chave {e.args[0]} não existe, ao inicializar as otimizações!")
    else:
      print("❌ Erro ao processar uma das estruturas indexadas por chave, a "
            f"chave {e.args[0]} não existe, ao otimizar a aplicação "
            f"{application_name}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao tentar gerar o log de submissão do trabalho para a
    # aplicação do usuário otimizada pelo script de otimização..
    return False

  # Quando tentamos acessar um objeto, um erro no código tentou acessar
  # um atributo que não existe no objeto.
  except AttributeError as e:
    print("❌ Erro ao acessar um dos objetos internos do script, um dos "
          "seus atributo não existe, ao otimizar a aplicação "
          f"{application_name}!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao tentar gerar o log de submissão do trabalho para a
    # aplicação do usuário otimizada pelo script de otimização..
    return False

  # Quando tentamos usar algum valor, um valor incorreto não suportado
  # ou fora de uma faixa de valores, foi usado.
  except ValueError as e:
    print("❌ Erro ao inicializar ou usar estruturas internas do script, ao "
          f"fazer a otimização para a aplicação {application_name}!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao tentar gerar o log de submissão do trabalho para a
    # aplicação do usuário otimizada pelo script de otimização..
    return False

  # Ocorreu alguma outra exceção inesperada.
  except Exception as e:
    print("❌ Erro desconhecido ao fazer a otimização da aplicação "
          f"{application_name}!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao tentar gerar o log de submissão do trabalho para a
    # aplicação do usuário otimizada pelo script de otimização..
    return False

def list_applications(applications_config):
  """
  Função para listar todas as aplicações que podem ser otimizadas pelo
  script de otimização. A função é usada pela opção -l ou --list do
  script. Para cada aplicação que pode ser otimizada, é mostrado o nome
  dado internamente para a aplicação, que é a chave para acessar a
  configuração da aplicação no dicionário applications_config, e os 
  possíveis nomes que podem ser usados pelo usuário para identificar a
  aplicação na linha de comando do script, depois do separador '--'.

  Parâmetros:
    applications_config (dict): Dicionário com todas as configurações
                                das aplicações que podem ser otimizadas
                                pelo script de otimização, sendo que
                                cada chave, associada e identificando
                                uma aplicação, tem uma referência para o
                                dicionário com as configurações dessa
                                aplicação.

  Retorna:
    bool: True se foi possível mostrar a lista com todas as aplicações
          que podem ter a suas execuções otimizadas pelo script de 
          otimização, ou False em caso contrário.
  """

  try:
    # Como desejamos mostrar a lista de aplicações, vamos varrer todas
    # as chaves no dicionário applications_config com as configurações
    # das aplicações, já que existe uma chave para cada aplicação que
    # pode ter a sua execução otimizada com uma referência para o
    # dicionário com as configurações da aplicação.
    for application_id in sorted(applications_config.keys()):
      # Armazena em application_config a referencia ao dicionário com as
      # configurações da aplicação identificada pela chave
      # application_id.
      application_config = applications_config[application_id]

      # Imprime as informações sobre os possíveis executáveis que podem
      # ser usados para identificar a aplicação, internamente
      # identificada por application_id, ou seja, os executáveis que
      # podem ser usados pelo usuário para indicar que deseja otimizar
      # essa aplicação. Os executáveis estão na chave 'executable_names'
      # do dicionário referenciado pela chave 'user' do dicionário
      # application_config com as configurações da aplicação. A mensagem
      # impressa indica o identificador interno da aplicação, e os nomes
      # dos executáveis que podem ser usados pelos usuários
      print(f"➡️ Aplicação {application_id}, possíveis nomes para os "
            "executáveis: "
            f"{', '.join(application_config['user']['executable_names'])}")

  # Devido a um erro no código, foi tentado o acesso de um campo de um
  # objeto referenciado por uma chave inexistente ao listar as
  # aplicações que podem ter as suas execuções otimizadas.
  except KeyError as e:
    print("❌ Erro ao processar uma das estruturas indexadas por chave, a "
          f"chave {e.args[0]} não existe, ao listar as possíveis aplicações "
          "que podem ter as suas execuções otimizadas")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção, retorna false para indicar que ocorreu
    # um erro ao listar as aplicações que podem ter as suas execuções
    # otimizadas.
    return False

  # Como conseguimos listar todas as aplicações que podem ter as suas
  # execuções otimizadas pelo script de otimização, retornamos True.
  return True

def get_custom_configurations(application_name, application_id, 
                              suggestions_map, user_args, 
                              application_partitions_list):
  """
  Função para verificar se o usuário passou opções customizadas para as
  possíveis sugestões de configuração. Para cada opção customizada
  associada a um dos componentes de uma configuração, verifica se uma
  foi passada e, para todos os parâmetros dessa opção, verifica se cada
  parâmetro está no formato i:e:s, usando a função 
  get_options_suggestion e, se não ocorreram erros ao verificar os
  parâmetros (ou seja get_options_suggestion retornou None), associa a
  lista de possíveis valores à opção de configuração customizada que
  está sendo avaliada. No momento, temos até três possíveis 
  configurações de recursos de possíveis configurações, para as quais o 
  usuário escolheu valores customizados, número de nos (nodes), número
  de processos por nó (process) e número de threads por processo 
  (threads). As possíveis componentes de uma configuração estão 
  definidas no dicionário suggestions_map.

  Parâmetros:
    application_name (str): Nome da aplicação passado na linha de
                            comando do script pelo usuário. Este
                            parâmetro é usado para informar um erro de
                            sintaxe em uma das strings, no formato 
                            i:e:s, passadas pelo usuário.
    application_id (str): Nome da aplicação usado internamente pelo 
                          script, que é a chave, no dicionário com as
                          configurações de todas as aplicações, para
                          acessar o dicionário com a configuração da
                          aplicação definida por application_id. Este 
                          parâmetro é usado para que o usuário reporte,
                          devido a um erro inesperado, o nome correto ao
                          administrador do sistema:
    suggestions_map (dict): Dicionário em que cada chave é o nome de
                            uma das componentes da melhor sugestão de
                            configuração na opção do script de
                            otimização usada para customizar os valores
                            desta componente e que, para cada chave, o
                            valor dela é o nome da componente usado ao
                            treinar os modelos para a aplicação.
    user_args (NameSpace): Objeto da classe NameSpace com os parâmetros
                           do script, que terão os valores passados pelo
                           usuário, se ele definiu o parâmetro, ou o 
                           valor default, se o usuário não definiu o 
                           parâmetro. Como uma configuração, no momento
                           pode ter um número de nós (nodes), número de
                           processos por nó (process) e número de 
                           threads por processo (threads), é obrigatória 
                           a existência desses parâmetros no objeto 
                           NameSpace.
    application_partitions_list list[dict]: Lista com is dicionários
                                            definindo as partições que
                                            podem ser usadas, sendo que
                                            uma partição pode ocorrer
                                            mais de uma vez na lista,
                                            devido a diferentes limites
                                            de uso dos recursos. A lista
                                            é somente usada para 
                                            clarificar ativos sobre
                                            valores que não podem ser
                                            escolhidos, listando todas
                                            as partições que estão
                                            disponíveis.

  Retorna:
    tuple: Uma tupla com dos elementos, o primeiro um booleano que será
           True se os valores customizados para cada componente da
           configuração foram definidos corretamente e sem erros de
           sintaxe, sendo que neste caso o segundo elemento será um
           dicionário que definirá, para cada chave associada a uma das
           componentes de uma configuração e tendo o seu nome, a lista
           de valores customizados definidos pelo usuário nas opções do
           script de otimização. Se algum erro ocorrer, como uma 
           componente de configuração que mão existe ou uma string no
           formato incorreto para uma das configurações, o primeiro
           elemento da tupla será False e o segundo parâmetro será None.
           Finalmente, se o usuário não definir nenhuma componente da
           configuração, será retornado True para o primeiro parâmetro e
           None para o segundo.
  """

  # Inicializa a variável que iniciará se o usuário definiu pelo menos
  # uma das componentes da configuração para False. Se alguma componente
  # for definida, mudaremos como veremos a variável para True.
  use_custom_config = False

  # Para cada componente de uma configuração que é definida ao executar
  # a aplicação para a qual estamos otimizando a sua execução, definida
  # pela variável script_config, que por sua vez é a referência da 
  # chave 'user' do dicionário com as configurações da aplicação, vamos
  # processar a lista de valores e obter a lista final de valores
  # customizados.
  for suggestion_name in suggestions_map:
    # Os parâmetros do script passados pelo usuário estão no objeto
    # NameSpace user_args. È obrigatório que exista a configuração 
    # definida pelo nome suggestion_name nos parâmetros do script, mesmo
    # que o usuário efetivamente não defina o parâmetro, pois neste caso
    # o seu valor seria None e a lista de parâmetros com uma única
    # string "1" seria usada pela função get_options_suggestion ao fazer
    # as conversões.
    if not hasattr(user_args, suggestion_name):
      # Se não existir a opção suggestion_name, então existe um erro no
      # arquivo de configuração da aplicação, pois é exigida uma opção
      # de configuração de um recurso que ainda não foi implementada.
      print(f"❌ A configuração necessária {suggestion_name} não existe nas "
            f"opções do script para a aplicação {application_id}.")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")

      # Neste caso, retorna False no primeiro parâmetro, para indicar
      # que um erro ocorreu ao tentar obter a lista de valores
      # customizados para uma das componentes de uma configuração, e
      # retornamos None na posição em que retornaríamos o dicionário,
      # definido mais a seguir no código, com as configurações 
      # customizadas para cada componente de uma configuração.
      return False, None
    elif getattr(user_args, suggestion_name) is not None:
      # Se o usuário definiu um conjunto de valores customizados no 
      # formato i:e:s para a componente suggestion_name da configuração,
      # então pelo menos uma componente foi definida e vamos retornar
      # um dicionário com as configurações customizadas. As outras 
      # componentes de configuração não definidas usarão a lista com uma
      # única string '1'. Devido a uma opção ter sido definida, a 
      # suggestion_name, a variável é alterada para True.
      use_custom_config = True

  # Se suggestion_name for True, então o usuário, como observado pela
  # avaliação do código anterior, definiu pelo menos uma componente de
  # uma configuração. 
  if use_custom_config:
    # Inicializa a variável custom_configurations com a referência para
    # a lista de valores customizados para cada componente de uma
    # configuração para um dicionário vazio.
    custom_configurations = {}

    # Como determinamos que o usuário definiu uma lista de strings no
    # formato i:e:s para pelo menos uma componente de uma configuração
    # então, para cada componente de uma configuração, definida pela
    # variável script_config que descrevemos anteriormente, vamos 
    # processar a lista de strings no formato i:e:s, usando a função
    # get_options_suggestion, lembrando que se e é omitido, é
    # considerado que é 1, s é omitido, é considerado que é s, e que se
    # s é omitido, é considerado igual a 1.
    for suggestion_name in suggestions_map:
      # Obtém a lista de strings no formato i:e:s, usando a função do
      # Python getattr sobre o objeto da classe NameSpace, para a opção
      # identificada pela string suggestion_name, para obter a
      # referência desta lista e armazenar esta referência na variável
      # suggestion_value
      suggestion_value = getattr(user_args, suggestion_name)

      # Depois de obtida a lista com as strings no formato i:e:s, usa a
      # função get_options_suggestion para processar essa lista e 
      # retornar a lista com os possíveis valores customizados e
      # definidos pelo usuário, para a componente de uma configuração
      # definida pelo nome suggestion_name e armazena o retorno da 
      # função que poderá ser uma referência para a lista se nenhum erro
      # ocorreu ao processar a lista com as strings, ou none em caso
      # contrário, e armazena o retorno na variável custom_params.
      custom_params = get_options_suggestion(suggestion_value)

      # Se custom_params for None, então ocorreu algum erro ao processar
      # a lista de strings no formato i:e:s para a componente com o nome
      # suggestion_name.
      if custom_params is None:
        # Como ocorreu um erro ao processar a lista, mostra o nome da
        # componente para o qual o processamento da lista de strings 
        # gerou um erro, indicando o nome da componente e a lista com as
        # strings.
        print(f"❌ Erro de sintaxe ao processar a opção --{suggestion_name} "
              f"com o valor {suggestion_value}!")

        # Como ocorreu um erro ao processar a lista de strings para uma
        # das componentes, retornamos uma tupla com False para o
        # primeiro elemento e None para o segundo.
        return False, None

      # Agora que obtemos com sucesso a lista com os possíveis valores
      # para a componente de uma configuração definida pelo nome
      # suggestion_name, obtemos primeiramente o maior valor desta
      # lista, para verificar se é possível ter esse maior valor.
      max_value_custom_params = max(custom_params)

      # Agora obtemos o maior valor possível para a componente definida
      # pelo nome suggestion_name considerando todas as possíveis 
      # esquemas de  partições dados na lista 
      # application_partitions_list, sendo que pode existir mais de uma
      # entrada para cada partição, pois podem definidos diversos
      # limites de recursos para uma partição, com o objetivo de
      # minimizar o tempo na fila de espera ao escolher como tempo
      # máximo o tempo mais próximo do tempo estimado para a melhor
      # sugestão de configuração que o script escolheu para a aplicação.
      # Verificamos, como antes, se a componente, definida pelo nome
      # suggestion_name existe, e indicamos novamente um erro informando
      # que a componente suggestion_name definida na configuração da
      # aplicação, não foi definida no dicionário de uma das partições
      # definidas no arquivo de configuração da aplicação.
      try:
        max_possible_value = max(
          [
            partition[suggestion_name] 
              for partition in application_partitions_list
          ]
        )
      except KeyError:
        print(f"❌ A configuração necessária {suggestion_name} não existe nas "
              "configurações de uma das partições da lista de partições da "  
              f"aplicação {application_id}.")
        print("❌ Por favor, reporte este erro ao administrador do sistema!")

        # Neste caso, retorna False no primeiro parâmetro, para indicar
        # que um erro ocorreu ao tentar obter um valor de um dos
        # componentes em uma dos dicionários com informações das
        # partições que podem ser usadas pela aplicação, e None na
        # posição em que retornaríamos o dicionário com as configurações 
        # customizadas para cada componente de uma configuração.
        return False, None

      # Agora, verificamos se o valor máximo da lista para a componente
      # de nome suggestion_name, é maior do que o valor máximo suportado
      # por uma das possíveis esquemas de partição que podem ser usados
      # pela aplicação.
      if max_value_custom_params > max_possible_value:
        # Se o valor máximo for maior, então nem todos os valores da
        # lista customizada pelo usuário podem ser usados. Neste caso,
        # ao invés de dar erro, vamos reportar os valores incorretos,
        # informando ao usuário que eles serão desconsiderados.

        # Para melhorar a legibilidade do aviso, varremos a lista com os
        # esquemas de partições para a aplicação para descobrir todas as
        # partições diferentes que podem ser usadas e construímos, 
        # usando o list comprehension do Python, a lista cuja referência
        # é armazenada na variável application_partitions_names, com os 
        # nomes de todas as partições.
        application_partitions_names = {
          partition['partition'] for partition in application_partitions_list
        }

        # Imprime a mensagem informando ao usuário que vamos
        # desconsiderar, para a componente definida pelo nome
        # suggestion_name, todos os valores maiores que o maior valor
        # que pode ser usado para essa componente, que foi armazenado 
        # em max_possible_value. Assim como nas outras mensagens, usamos
        # o nome da aplicação usado pelo usuário na linha de comando do
        # script e passado em application_name, e mostramos a lista com
        # todas as possíveis partições, como informações adicionais.
        print("⚠️ Descartando todos os valores para a opção \033[31m"
              f"{suggestion_name}\033[0m maiores do que {max_possible_value} "
              "permitidos pelas possíveis partições \033[1;34m"
              f"{', '.join(application_partitions_names)}\033[0m da aplicação "
              f"{application_name}!")

        # Depois de mostrar a mensagem, vamos manter, usando o list
        # comprehension do Python, somente os valores da lista
        # referência está em custom_params, que são iguais ou menores do
        # que max_possible_value.
        custom_params = [
          custom_value for custom_value in custom_params 
            if custom_value <= max_possible_value
        ]                 

      # Agora que processamos corretamente as lista de strings no
      # formato i:e:s para a componente com o nome suggestion_name, 
      # assim como removemos possíveis valores inválidos, vamos agora
      # armazenar a lista customizada, cuja referência está na variável
      # custom_params, na chave associada a componente da configuração,
      # sendo o nome da chave precisa ser o nome usado para a componente
      # ao treinar os modelos (porque precisamos usar os mesmos nomes
      # nas predições que usamos nos treinamentos), nome esse que é
      # obtido a partir do nome suggestion_name, usando o dicionário de
      # mapeamento 'suggestions_map' que mapeia cada nome da uma
      # componente no correspondente usado ao treinar o modelo, do
      # dicionário script_config com as configurações do script de 
      # otimização para a aplicação.
      custom_configurations[suggestions_map[suggestion_name]] = custom_params
  else:
    # Como o usuário não definiu nenhuma das componentes de uma
    # configuração, então não temos valores customizados para as
    # componentes da configuração, e com isso a variável 
    # custom_configurations será definida para None.
    custom_configurations = None

  # Retorna uma tupla cujo primeiro elemento é True, pois nenhum erro
  # ocorreu ao processar a lista de strings com configurações otimizadas
  # para uma configuração, se uma lista foi definida. Se pelo menos uma
  # lista foi definida par uma componente, retorna o dicionário com os
  # valores otimizados para as componentes, usando como chaves os nomes
  # dessas componentes usados ao treinar os modelos para a aplicação, 
  # referenciado por custom_configurations. Se nenhuma lista foi
  # definida retorna None porque neste caso custom_configurations é
  # None. 
  return True, custom_configurations

def get_template_params(application_name, user_args, application_args, 
                        application_partitions_list, suggestion, 
                        reversed_suggestions_map):
  """
  Função para gerar os parâmetros como as informações referentes à 
  execução otimizada da aplicação pelo script, usados pela função
  generate_submission_script para gerar o script de submissão final para
  o usuário a partir do modelo do script de submissão dessa aplicação. 
  Neste template, como veremos, existirão campos definindo todos os
  dados referentes a um script de submissão do SLURM, como os
  componentes da melhor sugestão de configuração (para o RAxML, número
  de nós, processos por nó e threads por processo), tempo máximo de
  execução, usu máximo de memória, a partição a ser usada, o nome do
  trabalho definido pelo usuário, se a execução é ou não exclusiva, e
  os parâmetros da aplicação passados pelo usuário ao usar o script de
  otimização após o nome que identifica a aplicação.

  Parâmetros:
    application_name (str): Nome da aplicação passado na linha de
                            comando do script pelo usuário. Este
                            parâmetro é usado para mostrar o nome da
                            aplicação usado pelo usuário na linha de
                            comando do script ao mostrar a ajuda com os
                            parâmetros que precisam obrigatoriamente ser
                            passados pelo usuário.
    user_args (NameSpace): Objeto da classe NameSpace com os parâmetros
                           do script, que terão os valores passados pelo
                           usuário, se ele definiu o parâmetro, ou o 
                           valor default, se o usuário não definiu o 
                           parâmetro. Foi passado para sabermos se o
                           usuário definiu a opção "-j" ou "--jobname"
                           com o nome do trabalho no script de
                           submissão.
    application_args list[str]: Lista com todos os parâmetros da 
                                aplicação passados pelo usuário. A lista
                                não inclui o nome da aplicação.
    application_partitions_list list[dict]: Lista com is dicionários
                                            definindo as partições que
                                            podem ser usadas, sendo que
                                            uma partição pode ocorrer
                                            mais de uma vez na lista,
                                            devido a diferentes limites
                                            de uso dos recursos. A lista
                                            é somente usada para 
                                            clarificar ativos sobre
                                            valores que não podem ser
                                            escolhidos, listando todas
                                            as partições que estão
                                            disponíveis.
    suggestion (dict): Objeto com as informações referentes a melhor
                       sugestão de configuração obtida pelo script de
                       otimização.
    reversed_suggestions_map (dict): Dicionário que mapeia, para cada
                                     componente de uma configuração
                                     como a melhor sugestão, o nome
                                     usado ao treinar os modelos, para o
                                     nome usado quando o usuário define
                                     valores para a componente.

    Retorna:
      dict: Dicionário em que a chave é uma das configurações
            necessárias para gerar o script de submissão com a execução
            otimizada para a aplicação, e a referência da chave depende
            da configuração definida pela chave. Existem as seguintes
            chaves:

            'application_name': Nome da aplicação, como passado pelo
                                usuário na linha de comando.
            'suggestion_params': dicionário com a melhor sugestão de
                                 configuração escolhida pelo script de
                                 otimização, mas na qual as componentes
                                 são referenciadas usando os nomes das
                                 opções correspondentes do script ao
                                 invés dos nomes usados ao treinar os
                                 modelos para a aplicação.  
            'job_name': Nome do trabalho quando o script de submissão 
                        for submetido. Se o usuário passar um nome pela
                        opção "-j" ou "--jobname" o script, será o nome
                        passado mas, se o usuário não passar o nome, 
                        será o nome da aplicação passado pelo usuário e
                        dado em application_name.
            'application_params': Lista de parâmetros da aplicação. É
                                  a lista application_args sem o
                                  primeiro elemento da lista, o nome da
                                  aplicação passado pelo usuário.
            'partition': Partição na qual o trabalho será submetido.
            'max_time': Tempo máximo que o trabalho submetido pode
                        executar.
            'max_memory': Quantidade máxima de memória que o trabalho
            'exclusive': Valor booleano que indica se o trabalho tem
                         execução exclusiva (True) ou não (False).
  """

  # Cria um dicionário com a melhor sugestão de configuração, sendo cada
  # chave uma das componentes dessa sugestão, e o valor referenciado 
  # pela chave o valor escolhido pelo script de otimização para esta
  # componente. O uso do dicionário reversed_suggestions_map, em que
  # cada chave mapeia o nome da componente usado ao treinar o modelo no
  # nome da componente usada pelo script de otimização, ocorre para
  # evitar que o script de otimização dependa dos nomes dados às
  # componentes ao treinar os modelos da aplicação. No momento, temos as
  # seguintes componentes que podem compor uma sugestão (o uso de todas
  # dependerá da aplicação sendo otimizada):
  #
  # 'nondes' : Número de nós da melhor sugestão de configuração.
  # 'process': Número de processos por nõ da melhor sugestão de
  #            configuração.
  # 'threads': Número de threads por processo da melhor sugestão de
  #            configuração.
  suggestion_mapped = {
    reversed_suggestions_map[k]:v 
    for k,v in suggestion['Suggestion'].items()
  }

  # Cria o dicionário com as informações para construir o script de 
  # submissão e para o log da aplicação. Os campos inicializados quando
  # o dicionário é criado são:
  # 'suggestion_params': Referência para o dicionário descrito
  #                      anteriormente, e armazenado na variável 
  #                      suggestion_mapped, que define, para cada
  #                      componente da melhor sugestão de configuração,
  #                      acessada pela chave com o nome deste componente
  #                      no script de otimização, o valor desta 
  #                      componente.
  # 'job_name': Nome do trabalho a ser submetido, definido pelo usuário
  #             pela opção -j ou --jobname do script, ou o nome da 
  #             aplicação passado pelo usuário na linha de comando se o
  #             usuário não usar as opções.  
  # 'application_params': Lista dos parâmetros da aplicação passados
  #                       pelo usuário na linha de comando do script de
  #                       submissão (o nome da aplicação não está na
  #                       lista).
  template_params = {
    'suggestion_params': suggestion_mapped,
    'job_name': (
      application_name 
      if user_args.jobname is None 
      else user_args.jobname
    ),
    'application_params': application_args,
  }

  # Verifica se existe o tempo predito para a sugestão, sendo que o
  # tempo somente existirá se for definida a chave 'time' do dicionário
  # 'estimated_parameters' do dicionário com as configurações da
  # aplicação.
  if 'Time' in suggestion.keys():
    # Se existir um tempo em segundos estimado para a melhor sugestão de
    # configuração, então vamos aproximar o tempo para o maior número
    # inteiro de segundos mais próximo (o tempo estimado, devido ao modo
    # que é calculado, em geral, não é um inteiro mas um número de ponto
    # flutuante). Este tempo será usado para restringir os esquemas da
    # lista de esquemas que podem ser usados.
    predicted_time = np.ceil(suggestion['Time'])
  else:  
    # Em caso contrário, vamos definir o tempo em 0, implicando que 
    # todos os esquemas serão considerados.
    predicted_time = 0

  # Ordena as partições, em ordem crescente, de acordo com os tempos de
  # execução, para evitar que a ordem precise ser imposta ao
  ordered_partitions_list =  sorted(application_partitions_list, 
                                    key=lambda x: x["max_time"])

  # Inicializa a variável partition_used com None, indicando que
  # inicialmente nenhum esquema pode ser usado para executar a aplicação
  # de acordo com a melhor sugestão de configuração e o tempo estimado
  # para esta sugestão, se o tempo foi estimado,
  partition_used = None

  # Verifica quais partições podem ser usadas para alocar os recursos
  # necessários para a melhor sugestão de configuração e que podem 
  # executa a aplicação se o modelo para predizer o tempo estimado foi
  # definido. Para fazer isso, vamos varrer a lista e adicionar na
  # lista valid_partitions_list somente os esquemas que podem ser
  # usados.
  for partition in ordered_partitions_list:
    # Vamos agora verificar se o esquema definido no dicionário
    # partition pode ser usado. Primeiramente, vamos ver se o tempo
    # máximo do esquema, dado pela chave 'max_time', é maior ou igual ao
    # tempo máximo, se ele foi estimado. Devido ao modo que 
    # valid_partition é definido, ele será um booleano, e será True se
    # o tempo máximo da partição for maior do que o tempo estimado para
    # a melhor sugestão de configuração (que é 0 se não estimamos o
    # tempo)), ou False em caso contrário. Note que se não existe um
    # modelo para predizer o tempo, então valid_partition sempre será
    # True, pois o tempo máximo do esquema sempre é maior do que 0.
    valid_partition = partition['max_time'] >= predicted_time

    # Agora vamos verificar se o esquema permite alocar os recursos 
    # necessários para executar a aplicação usando a melhor configuração
    # sugerida. Para fazer isso, verificamos se podem ser alocados os
    # recursos definidos por cada componente.
    for suggestion_name in suggestion['Suggestion']:
      # Vamos verificar se os recursos da componente definida em
      # suggestion_name podem ser alocados pelo esquema partition. Como
      # os nomes das componentes no dicionário 'Suggestion' do
      # dicionário suggestion com as informações da melhor sugestão de
      # configuração são os nomes das colunas das componentes usados ao
      # treinar os modelos para a aplicação, precisamos primeiramente 
      # mapeá-los nos nomes das componentes usados nas opções do script
      # de otimização e nos esquemas das partições, usando o dicionário
      # reversed_suggestions_map que mapeia a chave com o nome da 
      # componente ao treinar os modelos para o nome correspondente no
      # esquema.
      partition_suggestion_name = reversed_suggestions_map[suggestion_name]

      # Agora que obtivemos o nome partition_suggestion_name da
      # componente da melhor sugestão de configuração, vamos verificar,
      # usando a chave com o mesmo nome da componente no esquema, se
      # o valor máximo possíveis de recursos, definido pelo valor desta
      # chave em partition, é maior ou igual ao número de recursos 
      # necessários para essa componente da melhor sugestão de
      # configuração. A operação 'and' com o valor anterior de
      # valid_partition é para contabilizar a verificação anterior, que
      # pode ser a de uma componente (se a atualmente verificada não for
      # a primeira), ou a verificação anterior do tempo estimado de
      # execução, em caso contrário.
      valid_partition = (valid_partition 
                         and (partition[partition_suggestion_name] 
                              >= suggestion['Suggestion'][suggestion_name]
                             )
                        )
    # Depois de todas as verificações, se valid_partition ainda for
    # True, então o esquema o tempo máximo de execução do esquema é
    # maior do que o tempo estimado, se foi predito ou 0, e é possível
    # alocar todos os recursos necessários para executar a aplicação
    # usando a partição deste esquema e a melhor sugestão de
    # configuração. Como a lista com os esquemas foi ordenada de acordo
    # com os tempos máximos de execução, este esquema também será o que
    # tem o tempo de execução máximo mais próximo do tempo de execução
    # estimado se ele foi definido, ou será o esquema que pode ser usado
    # com o menor tempo máximo, se o tempo não foi estimado e foi
    # definido com o valor default 0. 
    # máximo de execução). 
    if valid_partition:
      # Como achamos o esquema válido e com o tempo mais próximo do 
      # tempo estimado se foi computado ou o com o menor tempo em caso
      # contrário, então definimos partition_used com uma referência 
      # para este esquema.
      partition_used = partition

      # Como já escolhemos o esquema, então podemos para o laço de
      # verificação dos esquemas, pois os outros esquemas válidos terão
      # tempos mais distantes do tempo estimado ou terão tempo máximos
      # de execução maiores devido a ordenação da lista de esquemas.
      break

  # Verificamos se um esquema valido foi escolhido, o que ocorrerá se
  # partition_used for diferente de None.
  if partition_used is None:
    # Como partition_used é None, então não existe um esquema válido na
    # lista de esquemas da aplicação. A partição usada será a default 
    # (para evitar erros, a partição default deveria ser a com todos os
    # recursos que sugerimos com os valores. A list comprehension
    # deveria retornar somente um gerador com somente um elemento, 
    # obtido com o next, pois o validados do JSON deveria impedir mais
    # de uma partição com o default igual a true e também todas as
    # partições com o default igual a false.
    partition_used = next(
      [
       partition for 
       partition in application_partitions_list if partition["default"]
      ]
    )
    # Verifica se o tempo da partição é maior do que o tempo predito, e
    # dá um aviso se isso ocorrer
    if predicted_time > partition_used['max_time']:
      print(f"⚠️ O tempo predito aproximado {predicted_time} é maior do que "
            f"o tempo máximo {partition_used['max_time']} de execução da "
            f"partição {partition_used['partition']}!")

  # Define a chave 'partition' do dicionario template_params com o nome
  # da partição ao usar o melhor esquema partition_used escolhido
  # anteriormente.
  template_params['partition'] = partition_used['partition']

  # Define a chave 'max_time' do dicionario template_params com o tempo
  # máximo de execução ao usar o melhor esquema partition_used escolhido
  # anteriormente.
  template_params['max_time'] = partition_used['max_time']

  # Define a chave 'max_memory' do dicionario template_params com o
  # quantidade máxima de memória que pode ser alocadas ao usar o melhor
  # esquema partition_used escolhido anteriormente.
  template_params['max_memory'] = partition_used['max_memory']  

  # Define a chave 'exclusive' do dicionario template_params com o valor
  # booleano que indica, ao usar o melhor esquema partition_used 
  # escolhido anteriormente, se a aplicação será executada exclusivamente
  # (True) ou não (False) nos nós do supercomputador.
  template_params['exclusive'] = partition_used['exclusive']  

  # Retorna o dicionário com as informações necessárias para gerar o
  # script de submissão a partir do script modelo para a aplicação cuja
  # execução está sendo otimizada, e pelo log dessa aplicação com as 
  # otimizações feitas pelos ao otimizar a execução da aplicação.
  return template_params


def submit_submission_script(script_file_name, template_content, 
                             user_config, verbose=False):
  """
  Função para executar um script de submissão gerado pelo script de
  otimização, que precisará estar em um arquivo no sistema de arquivos
  porque a submissão do script no sistema de gerenciamento do SLURM será
  feita por um programa executado externamente, por default o sbatch. Se
  script_file_name for uma string, então dará o caminho do arquivo com o
  script de submissão (este arquivo será gerado se o usuário usar a
  opção -s ou --script para salvar o script). Porém, se script_file_name
  for None, então o script de submissão gerado, passado dentro da string
  template_content, será salvo em um arquivo temporário que depois será
  usado para submeter o script que estava armazenado na string 
  template_content.

  Parâmetros:
    script_file_name (str | None): Se for uma string, caminho para o 
                                   arquivo com o script de submissão
                                   gerado pelo script de otimização, e
                                   que será usado ao submeter o script.
                                   Se for None, um arquivo temporário
                                   será usado, com o conteúdo do script
                                   armazenado na string
                                   template_content.
    template_content (str): String com o conteúdo do script de submissão
                            gerado pelo script de otimização, usada
                            quando o script não foi salvo em um arquivo
                            pelo usuário, que será salvo em um arquivo
                            temporário que será posteriormente usado
                            para submeter o script.
    user_config (dict): Dicionário com as configurações do script de
                        otimização.
    verbose (bool): Habilita a verbosidade da função, para mostrar 
                    informações sobre o stdout e o srderr da execução do
                    programa externo para submeter o script de
                    submissão.

  Retorna:
    int | None: Se o script de submissão foi submetido ao SLURM com
                sucesso pelo programa externo de submissão, definido na
                chave 'submission_program' do dicionário 'slurm' do
                arquivo de configuração user_config, retorna o
                identificador do trabalho submetido. Em caso contrário,
                ou seja, se a ocorreu algum erro ao submeter o script de
                submissão, retorna None.
  """

  # O objetivo do bloco try é de capturar eventuais exceções que ocorram
  # e mostrar as mensagens adequadas.
  try:
    # Variável para salvar o ID do trabalho submetido, que é esperado
    # ser retornado na tela pelo programa externo que faz a submissão do
    # script;
    job_id = None

    # Verificamos se um caminho do arquivo foi passado em
    # script_file_name.
    if script_file_name is None:
        # Como script_file_name é None, então o arquivo do script não
        # foi salvo, então devemos criar um arquivo temporário para
        # o script poder ser submetido pelo programa externo. Para
        # garantir a remoção deste arquivo no bloco finally que sempre
        # é executado, definimos a variável remove_temp_file com o valor
        # True. 
        remove_temp_file = True

        # Cria um arquivo temporário que será associado à variável temp.
        with tempfile.NamedTemporaryFile(mode='w+t', delete=False) as temp:
            # Dentro do ambiente, usamos a função write do objeto para
            # salvar o conteúdo do script de submissão salvo na string
            # script_file_name no arquivo referenciado por temp.
            temp.write(template_content)

            # Para poder usar o arquio, alteramos a variável passada, 
            # com o valor None, para a string com o caminho do arquivo
            # temporário, dado pelo campo nome do objeto temp.
            script_file_name = temp.name 

        if DEBUG_CODE:
          print(f"🐛 Arquivo temporário {script_file_name} criado para "
                "armazenar o script de submissão.")
    else:
      # Como script_file_name não é None, então ele é o caminho para o
      # arquivo do script de submissão que o usuário salvou usando a
      # opção -s ou --script. Neste caso, não devemos remover o arquivo
      # no bloco finally, então definimos remove_temp_file para False.
      remove_temp_file = False

    # Descobre o nome do programa externo que será usado para submeter
    # o script de submissão armazenado no arquivo dado por 
    # script_file_name e armazena uma referencia para o nome em
    # submission_program. O seu nome está armazenado na chave  
    # 'submission_program' do dicionário acessado pela chave 'slurm' do
    # dicionário user_config com as configurações do script de
    # otimização.
    submission_program = user_config["slurm"]["submission_program"]

    # Executa o programa para submeter o script de submissão usando o
    # programa externo definido em submission_program, usando o método
    # estático run da classe subprocess do Python usada para executar
    # programas externos. O primeiro parâmetro é uma lista com os 
    # parâmetros, como seriam digitados em um terminal, ou seja, o
    # nome do programa que faz za submissão, submission_program, e o 
    # seu parâmetro, o caminho para o arquivo com o script de submissão.
    # O segundo parâmetro (capture_output) igual a True diz que
    # desejamos capturar toda a saída do stdout e strerr gerada pelo
    # programa externo, ou seja, a saída que seria gerada depois de
    # executar o comando definido pelo primeiro parâmetro no terminal. O 
    # terceiro parâmetro (text) igual a True indica que o arquivo
    # temporário com a saída do programa externo deve ser aberto como 
    # um arquivo de texto. Finalmente, o quarto parâmetro (check) igual
    # a True define que a exceção subprocess.CalledProcessError deve
    # ser gerada se a retorno (acessado no terminal com $?) do programa
    # externo de submissão for diferente de zero. o objeto result tem
    # as informações referentes a execução so programa externo,
    # incluindo a saída stdout em que estará a mensagem com a ID do
    # trabalho se a submissão foi feita com sucesso.
    result = subprocess.run([submission_program, f"{script_file_name}"], 
                            capture_output=True, text=True, check=True)   

    # Mensagem para informar que o script de submissão foi submetido com
    # sucesso, pois uma falha na execução do script, como um erro gerado
    # pelo programa externo de submissão, iria gerar a exceção
    # subprocess.CalledProcessError, tratada a seguir em um bloco 
    # expect.
    print("➡️ Script de submissão submetido com sucesso!")

    # Para obter o ID do trabalho da saída do programa de submissão, 
    # precisamos saber como encontrar exatamente o ID nessa saída. A
    # expressão regular armazenada na chave 'submission_message' do 
    # dicionário referenciado pela chave 'slurm' do dicionário, será
    # usada para obter o ID nessa saída. A função compile da biblioteca
    # re nativa do Python é usada para validar a expressão regular e
    # retorná-la em um objeto que será salvo em job_id_regex.
    job_id_regex = re.compile(user_config['slurm']['submission_message']) 

    # Depois de validada a expressão regular e armazenada no objeto 
    # job_id_regex, ela é usada como parâmetro para a função de busca
    # search da biblioteca re junto com a saída stdout do programa de
    # submissão dada em result.stdout, que irá retornar os textos 
    # armazenados em result.stdout que casam (match) com a expressão
    # regular validada em job_id_regex. Todos os textos armazenados são
    # retornados no objeto retornado pela função search e armazenado
    # em resultado.
    resultado = re.search(job_id_regex, result.stdout)

    # Os textos casados retornados em resultado podem ser acessados pela
    # função group do objeto resultado. O texto com o ID do trabalho
    # será o segundo texto casado (o primeiro será )
    job_id = resultado.group(1) 

    # Depois de obter o ID do trabalho submetido, imprime ele na tela.
    print(f"➡️ O trabalho foi submetido com o identificador {job_id}.")

    # Impressão de depuração para ver o código de retorno ao executar o
    # programa externo que submete o trabalho. Como habilitamos a
    # geração subprocess.CalledProcessError, o retorno deveria sempre
    # ser 0.
    if DEBUG_CODE:
      print("🐛 O código de retorno da execução do programa de submissão "
            f"{submission_program} foi {result.returncode}")
      print("🐛 O campo returncode do objeto CompletedProcess deveria ser 0, "
            "pois um valor diferente de 0 deveria gerar a exceção "
            "subprocess.CalledProcessError.")

    # Imprime a saída da execução do programa de submissão do script, 
    # primeiro a saída em stdout e depois a saída em stderr. No terminal
    # as saídas são impressas juntas e intercaladas.
    if verbose:
      # Imprime a saída do stdout da execução do programa de submissão.
      print(f"➡️ stdout da execução de {submission_program}:\n\n")
      print(result.stdout)

      # Imprime a saída do stderr da execução do programa de submissão.
      print(f"\n\n➡️ stderr de execução de {submission_program}:\n\n")
      print(result.stderr)      

  # Exceção gerada quando o programa externo de submissão termina a sua
  # execução com erro, indicando que não foi possível submeter o script
  # de submissão.
  except subprocess.CalledProcessError as e:
    print(f"❌ Não foi possível executar o comando {submission_program}!")
    print(f"❌ Código de saída: {e.returncode}")
    print(f"❌ mensagem de erro: {e.stderr}")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")
  # Exceção gerada se o nome do programa externo que faz a submissão,
  # armazenado em submission_program, não existir.
  except FileNotFoundError:
    print(f"❌ O programa {submission_program} não foi achado no sistema!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")
  except PermissionError as e:
    print("❌ O usuário não tem permissão para usar o programa "
          f"{submission_program} ou não tem permissão para criar arquivos "
          "temporários!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")
# Exceção que ocorre se algum erro de I/O ocorrer, pode ser quando 
  # tentamos executar o programa externo que faz a submissão, ou um erro
  # ao gerar o arquivo temporário.
  except IOError as e:
    print(f"❌ Não foi possível criar o arquivo temporário. {e.filename}")
    print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

  # Aqui vamos, se necessário, remover o arquivo temporário. Foi
  # escolhido o finally porque este bloco é executado mesmo quando uma
  # exceção ocorrer.
  finally:
    # Se criamos um arquivo temporário, então vamos removê-lo, pois já
    # submetemos o arquivo usando o programa externo de submissão.
    if remove_temp_file:
      # Mensagem de depuração para mostrar o nome do arquivo temporário
      # que será removido, cuja referência ao nome copiamos para
      # script_file_name (como foi necessário criar um arquivo
      # temporário, script_file_name era inicialmente None, indicando
      # que o usuário não usou a opção -s ou --script para salvar o
      # arquivo com o script de submissão).
      if DEBUG_CODE:
        print(f"🐛 Tentando remover o arquivo temporário {script_file_name}.")
      try:
        # Verifica se o arquivo temporário realmente existe, usando a 
        # função exists da classe path da biblioteca os (que permite usar
        # as funções das bibliotecas do sistema operacional).
        if os.path.exists(script_file_name):
          # Se existir, remove o arquivo temporário, usando a função
          # remove da biblioteca os, que chama a função do sistema
          # operacional para remover o arquivo com o caminho
          # script_file_name.
          os.remove(script_file_name)    

        # Se a depuração estiver habilitada, gera uma mensagem
        # informando que o arquivo script_file_name foi removido com
        # sucesso.  
        if DEBUG_CODE:
          print(f"🐛 Arquivo temporário {script_file_name} removido com "
                "sucesso.")

      # Se algum erro ocorrer ao executar a função exists ou remove da
      # biblioteca os, a exceção OSError é gerada.
      except OSError as e:
        # Se a exceção OSError foi gerada, então ocorreu algum erro ao
        # verificar a existência do arquivo temporário (exists) ou ao
        # remover esse arquivo. Somente imprimimos a mensagem se a
        # depuração não estiver habilitada, pois ainda não sei se é
        # interessante o usuário ver uma mensagem de um arquivo que ele
        # nem sabia que existia.
        if DEBUG_CODE:
          print(f"⚠️ Não foi possível remover o arquivo {e.filename}")
          print(f"⚠️ Código do erro: {e.errno}; Mensagem: {e.strerror}!")

  # Retorna o identificador do trabalho se o programa externo de
  # submissão conseguiu submeter o script de submissão sem erros, ou 
  # None se não foi possível executar o script de submissão.
  return job_id

def optimize_application(configs_file_path, system_config, application_config, 
                         application_id, user_config, application_args, 
                         predictors_info_config, user_args):
  """
  Função principal do script de otimização, que recebe os argumentos do
  sistema, os argumentos do usuário, os parâmetros da sugestão de 
  configuração e todos os parâmetros da aplicação definidos pelo
  usuário, e que será usada para otimizar a execução da aplicação, 
  gerando o script de submissão para a aplicação, que pode ser salvo
  pelo usuário, submetendo o script de submissão, se o usuário assim
  desejar, e salvando os dados referentes a otimização da execução, ou
  seja, a melhor sugestão de configuração, os parâmetros obrigatórios da
  aplicação, tando os passados pelo usuário ao script de otimização,
  como os parâmetros, obtidos após as conversões, que serão efetivamente
  usados pelo modelo que prediz a variável alvo cujo valor mínimo é
  usado para escolher a sugestão (no momento, usamos o EDP), e pelo
  modelo que estima o tempo de execução para a melhor sugestão de 
  configuração e os parâmetros da aplicação convertidos (no moment, 
  usamos o ElapsedRaw), o menor valor da variável alvo usado para
  escolher a melhor sugestão, o nome do trabalho (dado pelo usuário ou
  o nome da aplicação usado pelo usuário), o ID do trabalho retornado
  pelo programa externo usado para submeter o script de submissão, e
  todos os parâmetros da aplicação, separados por ",". O separador do
  arquivo do log é o "|" e existe um arquivo de log para cada aplicação
  cuja execução pode ser otimizada pelo script de submissão.

  Parâmetros:
    configs_file_path (Path): Objeto da classe Path representando o
                              caminho completo em que todas os arquivos
                              de configuração são salvos.
    system_config (dict): Dicionário com as configurações gerais
                          relacionadas aos scripts de otimização e de
                          treinamento. No caso da função, iremos usar
                          chave 'predictors_path' com o nome do
                          diretório em que os arquivos pickle com os
                          preditores para cada aplicação são 
                          armazenados, e a chave 'templates_path' com o
                          nome do diretório em que são armazenados os
                          arquivos modelo (template) do script de 
                          submissão para cada aplicação que pode ter a
                          sua execução otimizada pelo script de
                          otimização.
    application_config (dict)): Dicionário com todas as configurações da
                                aplicação que o usuário deseja otimizar
                                a sua execução.
    application_id (str): Nome interno da aplicação, usado para as 
                          impressões de erro referentes à bugs no código
                          do script de otimização.
    user_config (dict): Dicionário com as configurações do script de
                        otimização.
    application_args list[str]: Lista com todos os parâmetros da 
                                aplicação passados pelo usuário. A 
                                lista inclui o primeiro parâmetro, o
                                nome da aplicação.
    predictors_info_config (dict): Dicionário com as informações dos
                                   preditores, que é usado para ler os 
                                   preditores usados para fazer a 
                                   sugestão da melhor configuração de
                                   execução das aplicações. Cada
                                   aplicação tem um preditor, definido 
                                   por uma chave do dicionário igual ao
                                   nome da aplicação e o valor sendo o
                                   nome do arquivo que armazena o
                                   preditor no diretório de preditores.
    user_args (NameSpace): Objeto da classe NameSpace com os parâmetros
                           do script, que terão os valores passados pelo
                           usuário, se ele definiu o parâmetro, ou o 
                           valor default, se o usuário não definiu o 
                           parâmetro. 
    
  Retorna:
    bool: True se tivemos sucesso em fazer todas as tarefas necessárias
          a otimização da execução da aplicação, como a leitura dos
          parâmetros obrigatórios da aplicação, a conversão desses
          parâmetros, a estimativa da melhor sugestão de configuração e
          outros dados como, quando definido, o tempo estimado de
          execução desta configuração, a geração dos parâmetros 
          necessários para gerar o script de submissão, a submissão do
          script se o usuário usou a opção -r ou --run, e a geração do
          log quando o script é submetido. Se alguma das operações 
          descritas anteriormente falhar, retorna False.
   """

  # Inicialmente, definimos o nome da aplicação para None, para adequar
  # as mensagens das exceções geradas se uma delas ocorrer antes de
  # obtermos o nome da aplicação.
  #application_name = None
  
  try:
    # Determina o diretório dos arquivos de configuração das aplicações.
    # Ele será o subdiretório 'applications' do diretório base com
    # todas as configurações usadas pelos scripts de otimização e de
    # treinamento.
    # TODO: Talvez seja interessante definir o nome como uma chave no
    #       arquivo de configuração do sistema (o diretório também é
    #       usado pelo script de treinamento).
    application_configs_dir_path = configs_file_path / 'applications'

    # O nome da aplicação é o primeiro parâmetro da lista de parâmetros
    # da aplicação passados pelo usuário, sendo o que segue o separador
    # "--".
    application_name = application_args[0]

    # Armazena o nome default em que o script de submissão será salvo. O
    # nome é definido pela chave 'default_script_name' do dicionário com
    # as configurações do script de otimização.
    default_script_name = user_config["default_script_name"]

    # Verifica se pelo menos uma das opções -S ou --suggestion, -s ou
    # --script e -r ou --run foi passada pois, se nenhuma for passada,
    # não foi definido o que fazer com a melhor sugestão de
    # configuração.
    if not user_args.suggestion and not user_args.script and not user_args.run:
      print("⚠️ Não foi definida uma opção para definir o que devemos "
            "fazer com a otimização da execução da aplicação! Supondo que é "
            "para salvar o script de submissão no arquivo com o nome default "
            f"de {default_script_name}!")

      # Variável que será usada para informar que somente a sugestão
      # deve ser mostrada, neste caso igual a False porque nenhuma opção
      # foi passada, então vamos considerar a -S ou --suggestion como a
      # default.
      only_show_suggestion = False
    else:
      # Se pelo menos uma das opções -S ou --suggestion, -s ou--script e
      # -r ou --run foi definida, então only_show_suggestion dependerá
      # de a opção -S ou --suggestion ter sido usada pelo usuário.
      only_show_suggestion  = user_args.suggestion

    # Para facilitar o acesso, define uma variável com uma referência
    # para as configurações da aplicação usadas pelo script de
    # otimização.
    script_config = application_config['user']

    # Para facilitar o acesso, define uma variável com uma referência
    # para as configurações do gerenciador SLURM usadas pelo script de
    # otimização.
    application_partitions_list = script_config['slurm']

    # Para facilitar o acesso, define uma variável suggestions_map com o 
    # dicionário que mapeia o nome de cada componente em cada opção de
    # customização do script de otimização para cada nome correspondente
    # usado ao treinar os modelos para a aplicação. A chave do dicionário
    # é o nome da opção da componente no script de otimização e a
    # referência da chave o nome como usado ao treinar os modelos.
    suggestions_map = script_config['suggestions_map']

    # Usa a função process_application_params para descobrir os valores,
    # passados pelo usuário pela linha de comando do script de
    # otimização e converter esses parâmetros para os efetivamente
    # usados ao fazer as predições, necessárias para escolher a melhor
    # sugestão de configuração e, se o modelo estiver definido, o tempo
    # estimado desta melhor sugestão. A função retorna uma tupla com
    # três elementos:
    #
    # - Objeto da classe NameSpace, cuja referência será armazenada em
    # required_application_params, com os parâmetros obrigatórios da
    # aplicação, passados pelo usuário na linha de comando do script de 
    # otimização.
    # - Lista de strings com os parâmetros não processados da aplicação,
    # ou seja, os parâmetros que não são obrigatórios, cuja referência
    # será armazenada em other_applications_params. Somente usamos esta
    # referência nas mensagens de depuração.
    (
      required_application_params, other_applications_params
    ) = process_application_params(application_name, application_args[1:], 
                                   script_config)

    # Depois de ter obtido os argumentos obrigatórios da aplicação, 
    # processa esses argumentos, fazendo as conversões necessárias para
    # obter os argumentos da aplicação que efetivamente foram usados ao
    # treinar os modelos e que, portanto, são necessários para fazer as
    # predições do modelo auxiliar para escolher a melhor sugestão de
    # configuração e o modelo para estimar o tempo de execução desta
    # sugestão. Como vimos na descrição da função convert_user_params, 
    # será retornado um dicionário, armazenado em 
    # user_application_params, com cada argumento e o seu valor, depois
    # de feitas as conversões, que são definidas em uma lista de tuplas
    # referenciadas pela chave 'conversions' do dicionário com as
    # configurações do script para a aplicação. Se o retorno for None,
    # então isso indicará que algum erro ocorreu em uma das conversões.
    user_application_params = convert_user_params(required_application_params, 
                                                  script_config['conversions'], 
                                                  application_configs_dir_path)  

    # Se o parâmetro required_application_params for None e não uma
    # referência para um objeto Namespace, então ocorreu algum erro ao
    # processar as opções obrigatórias da aplicação (por exemplo, um 
    # erro seria exatamente o usuário não passar uma dessas opções).
    if required_application_params is None:
      # Como required_application_params é None, então vamos informar ao
      # usuário do script que um erro ocorreu ao processar as opções
      # obrigatórias da aplicação.
      print("❌ Erro ao processar uma dos parâmetros da aplicação!")

      # Como a aplicação não pode ter a sua execução otimizada, então
      # retornamos False.
      return False

    # Se o parâmetro user_application_params for None e não uma
    # referência para um dicionário, então ocorreu algum erro ao
    # converter os parâmetros obrigatórios da aplicação (por exemplo, um 
    # erro seria exatamente o usuário não passar uma dessas opções).
    if user_application_params is None:
      # Como user_application_params é None, então vamos informar ao
      # usuário do script que um erro ocorreu ao converter as opções
      # obrigatórias da aplicação.
      print("❌ Erro ao converter uma dos parâmetros da aplicação!")

      # Como a aplicação não pode ter a sua execução otimizada, então
      # retornamos False.
      return False

    # Imprime as informações de processamento da aplicação se as
    # mensagens de depuração estiverem habilitadas.
    if DEBUG_CODE:
      print("🐛 Parâmetros obrigatórios processados da aplicação: "
            f"{required_application_params}")
      print("🐛 Parâmetros não necessários às predições dos modelos: "
            f"{other_applications_params}")
      print("🐛 Parâmetros da aplicação obrigatórios depois das conversões, "
            "com os valores usados ao fazer as predições: "
            f"{user_application_params}")

    # Verifica se o usuário customizou as componentes das configurações
    # utilizando as opções correspondentes da linha de comando do
    # script de otimização, usando a função get_custom_configurations. A
    # função retorna uma tupla, em que o primeiro elemento indica se 
    # o processamento dos parâmetros, se o usuário definiu pelo pelos
    # uma componente customizada usando uma das opções do script, foi
    # feito corretamente (True), ou ocorreu algum erro ao processar os
    # parâmetros (False). Se nenhuma opção de customização for usada,
    # será retornado True. O segundo elemento será o dicionário com os
    # valores otimizados para as componentes das configurações, se o 
    # usuário usou pelo menos um das opções do script de otimização 
    # para customizar as componentes de uma configuração, e se os 
    # parâmetros foram corretamente processados, ou None se o usuário
    # não usou nenhuma opção para customizar as componentes ou se algum
    # erro ocorreu ao processar as opções.
    status, custom_suggestions = get_custom_configurations(
      application_name, 
      application_id, 
      suggestions_map, user_args,
      application_partitions_list
    )
    # Verifica se algum erro ao processar os valores customizados para
    # as componentes da configuração.
    if not status:
      # Se status for False, então o usuário definiu pelo menos uma 
      # opção de customização de uma componente da configuração e
      # ocorreu algum erro ao processar uma das opções do script de
      # otimização. Geramos uma mensagem para indicar o erro ao usuário.
      print("❌ Erro ao processar uma das opções customizadas!")

      # Como a aplicação não pode ter a sua execução otimizada, então
      # retornamos False.
      return False

    # Determina o caminho em que está o arquivo pickle do preditor para
    # a aplicação que o usuário deseja otimizar a sua execução. O
    # caminho é uma junção do caminho BASE_FILES_PATH, o diretório raiz
    # dos arquivos dos scripts de otimização e treinamento, o nome do
    # diretório em que todos os arquivos pickle com os preditores são
    # salvos pelo script de treinamento, dado na chave 'predictors_path'
    # do arquivo de configuração dos scripts, e o nome do arquivo do
    # preditor nesse diretório, definido pela chave application_id, a
    # mesma chave usada para identificar a aplicação no dicionário 
    # applications_configs com as configurações de todas as aplicações.
    predictor_path = (BASE_FILES_PATH 
                      / Path(system_config['predictors_path']) 
                      / predictors_info_config[application_id]
    )

    # Lê o preditor treinado pelo script de treinamento para a aplicação
    # que o usuário está otimizando a execução usando o script de 
    # otimização. O preditor é composto pelo modelo auxiliar, que prevê
    # o valor da variável alvo (no momento estamos usando a EDP) para
    # todas as possíveis configurações de execução, que podem ser as
    # mesmas usadas ao treinar o modelo ou as obtidas pela customização
    # das componentes das configurações pelo usuário e, se for definido,
    # o modelo auxiliar para estimar o tempo de execução da melhor
    # sugestão de configuração. A referência do preditor, lido de um
    # arquivo no formato .pickle, é salvo como um objeto da classe 
    # SuggestionsPredictor, descrita e implementada no arquivo 
    # Suggestions.py, na variável predictor.
    predictor = SuggestionsPredictor.load_predictor(predictor_path)

    # Verifica se existem regras de exclusão definidas para as
    # configurações de execução da aplicação. Isso ocorrerá se a chave  
    # 'custom_restrictions' estiver definida no dicionário com as 
    # configurações da aplicação lidas do arquivo de configuração da 
    # aplicação. Se existirem, armazena a lista com as regras definidas 
    # ara a aplicação na variável application_restrictions e, em caso, 
    # contrário, define a variável para uma lista vazia. Para fazer 
    # isso, usamos a função get do dicionário que permite definir
    # valores default se a chave não existir no dicionário.
    application_restrictions = script_config.get('custom_restrictions', [])

    # Verifica se existem regras de exclusão definidas para as 
    # configurações de execução gerais, válidas para qualquer aplicação. 
    # Isso ocorrerá se a chave 'custom_restrictions' estiver definida no
    # dicionário com as configurações do script de otimização lidas do
    # arquivo de configuração do script. Se existirem, armazena a lista 
    # com as regras gerais na variável script_restrictions e, em caso, 
    # contrário, define a variável para uma lista vazia. Para fazer 
    # isso, usamos a função get do dicionário que permite definir 
    # valores default se a chave não existir no dicionário.
    script_restrictions = user_config.get('custom_restrictions', [])

    # Define a lista com todas as regras de exclusões das configurações,
    # ou seja, a concatenação das listas application_restrictions e 
    # script_restrictions, na variável all_restrictions.
    all_restrictions = application_restrictions + script_restrictions

    # Como não existe necessidade de avaliar restrições se os usuários
    # não customizaram cada uma das componentes de uma configuração,
    # porque as configurações usadas serão as obtidas de execuções reais
    # da aplicação, deveremos definir as restrições somente se o usuário
    # fez customizações. Além disso, também precisamos ter exclusões 
    # definidas, ou seja, a lista all_restrictions não pode estar vazia.
    # Logo, definiremos as regras para a exclusão se a lista 
    # referenciada por all_restrictions não for vazia e se a variável
    if custom_suggestions is not None and all_restrictions:
      predictor.set_restrictions(all_restrictions)

    # Imprime as informações do preditor, incluindo as regras de 
    # exclusão das configurações se as mensagens de depuração estiverem
    # habilitadas.
    if DEBUG_CODE:
      predictor.show_object_info()

    # Para facilitar o acesso, definimos a variável
    # categorical_parameters as colunas categóricas que devem ser
    # convertidas usando o OneHotEncoder da scikit-learn, ou None se
    # nenhuma conversão foi definida. Para habilitar as conversões,
    # a chave 'categorical_parameters' deve ser definida no 
    # dicionário da aplicação, sendo que ela aponta para um
    # dicionário em que cada chave é uma variável categórica 
    # diferente, e a referência da chave é para uma lista com as 
    # possíveis categorias. Uma lista vazia habilita a detecção 
    # automática das categorias. Para cada possível categoria de
    # uma das variáveis categóricas, será criada uma coluna composta
    # pelo nome da variável categórica, um "-"", e o nome da 
    # categoria. Isso é repetido para cada variável categórica
    # definida por uma chave do dicionário. Todas as colunas das
    # variáveis categóricas serão removidas do conjunto de dados.
    categorical_parameters = application_config.get(
      'categorical_parameters', None
    )

    # Agora que o preditor foi lido e referência ao seu objeto armazenada
    # na variável predictor, vamos usar a função get_suggestion para
    # obter a melhor sugestão de configuração. Como vimos, os parâmeros
    # da aplicação obrigatórios convertidos e usados nas predições, 
    # estarão definidos no dicionário user_application_params, e o
    # segundo parâmetro custom_suggestions deverá ser um dicionário com
    # os possíveis valores das componentes de uma configuração, se 
    # valores customizados foram definidos pelo usuário do script de
    # otimização, ou None se deverão ser consideradas todas as 
    # configurações usadas ao treinar os modelos do preditor. Também
    # precisamos fazer as conversões das variáveis categóricas usando o
    # OneHotEncoder, se for necessário, o que ocorrerá se a variável
    # categorical_parameters não for None. O parâmetro verbose igual a
    # DEBUG_CODE, habilita a verbosidade interna da classe
    # SuggestionsPredictor se a depuração do código, definida pela 
    # variável de ambiente DEBUG_CODE, for "true", "1", "yes", "on",
    # "t" (a definição não é sensível ao caso).
    suggestion = predictor.get_suggestion(user_application_params, 
                                          custom_suggestions,
                                          categorical_parameters, 
                                          verbose=DEBUG_CODE)

    # Cria um dicionário reversed_suggestions_map com o mapeamento
    # reverso para a impressão das informações da melhor sugestão de 
    # configuração a partir do dicionário suggestions_map, ou seja, para
    # cada par chave, nome, o nome passa a ser a chave e a chave o nome.
    # Logo, neste dicionário, cada chave é o nome da componente da
    # melhor sugestão de configuração como usado ao treinar os modelos e
    # a referência da chave é o nome correspondente da componente na
    # opção de customização do script de otimização. É usada para
    # imprimir a melhor sugestão de configuração usando nomes para as
    # componentes que sempre serão os mesmos (os nomes das opções) ao
    # invés de mostrar os nomes que dependem da base de dados usada ao
    # treinar os modelos do preditor da aplicação.
    reversed_suggestions_map = {
      v:k for k, v in suggestions_map.items()
    }

    # Imprime as possíveis, se existirem, configurações customizadas que
    # foram excluídas porque violavam as condições de configuração da
    # aplicação, se a verbosidade estiver habilitada. Isso somente 
    # ocorrerá se o usuário definiu as configurações customizadas (não 
    # deveria ocorrer com as  configurações não customizadas, pois a
    # função de filtragem check_configurations somente é chamada,
    # durante os processamentos feitos pela função get_suggestion,
    # somente quando as componentes de uma configuração são customizados
    # pelo usuário).
    if user_args.verbose and custom_suggestions is not None:
      SuggestionsPredictor.print_excluded_configurations(
        suggestion, 
        suggestion_map=reversed_suggestions_map 
    )

    # Agora vamos processar as opções do script de otimização que
    # definem o que deve ser feito com a melhor sugestão de configuração
    # para a aplicação. Como descrevemos no manual, temos as seguintes
    # opções:
    #
    # -S ou --suggestion: Somente imprime a melhor sugestão de
    #                     configuração (ou seja, ignora as opções -S ou
    #                     --script e -r ou --run). Se a opção foi
    #                     usada, ou se nenhuma das opções foi usada
    #                     only_show_suggestion será True.
    # -s ou --script: Salva o script de submissão obtido a partir das
    #                 informações referentes à melhor sugestão de 
    #                 configuração, da melhor partição e do modelo do
    #                 script de submissão para a aplicação, se a opção
    #                 -S ou --suggestion foi usada.
    # -r ou --run: Executa o script de submissão gerado, usando o 
    #              programa externo definido na chave
    #              'submission_program' do dicionário acessado pela 
    #              chave 'slurm' do arquivo de configuração do script
    #              de otimização. A opção é ignorada se se a opção
    #                 -S ou --suggestion foi usada.

    # Se a opção -S ou --suggestion ou a verbosidade estiver habilitada,
    # devemos imprimir a melhor sugestão de configuração e, no caso da
    # verbosidade habilitada outras informações referentes à melhor
    # sugestão de configuração, como a tabela com todas as configurações
    # testadas, todos os valores correspondentes preditos para a
    # variável alvo pelo modelo auxiliar usado para escolher a melhor
    # sugestão, o menor valor para esta variável alvo, a posição deste
    # menor valor no vetor com todos os valores preditos e,
    # consequentemente, a posição da melhor sugestão de configuração na
    # tabela com todas as configurações.
    if only_show_suggestion or user_args.verbose:
      # Se a opção -s ou --suggestion foi passada ao script de
      # otimização, ou se verbose foi usado, imprimimos as informações
      # com os valores de cada componente da melhor sugestão de 
      # configuração e, se a verbosidade estiver habilitada, outras 
      # informações referentes à melhor sugestão de configuração.
      SuggestionsPredictor.print_suggestion(
        suggestion, 
        suggestion_map=reversed_suggestions_map, 
        show_score=user_args.verbose, 
        show_X=user_args.verbose, 
        show_y_pred=user_args.verbose, 
        show_time=user_args.verbose
      )

      # Se a opção de -S ou --suggestion foi usada, então deveremos 
      # terminar a função, pois neste case o usuário somente desejava
      # obter a melhor sugestão de configuração.
      if only_show_suggestion:
        # Retornamos True, porque a melhor sugestão de configuração foi
        # corretamente obtida mas somente mostrada como requisitado pelo
        # usuário.
        return True

    # Gera o dicionário com todas as informações necessárias para gerar
    # o script de submissão e o log de submissão do script se o usuário
    # solicitou a submissão automática do script, usando a função
    # get_template_params. Esse dicionário tem todas as informações
    # necessárias para submeter um script, como as componentes da
    # melhor sugestão de configuração, que definem como is recursos de
    # processamento devem ser usados, a partição a ser usada, o tempo
    # máximo de execução, o uso máximo de memória, se o uso das máquinas
    # é ou não exclusivo, e todos os parâmetros da aplicação passados
    # pelo usuário na linha de comando do script de otimização.
    template_params = get_template_params(application_name, user_args, 
                                          application_args[1:], 
                                          application_partitions_list,
                                          suggestion, 
                                          reversed_suggestions_map)

    # Verifica se ocorreu algum erro ao gerar o dicionário
    # template_params.
    if template_params is None:
      # Se template_params for None, então ocorreu um erro de
      # processamento ao gerar o dicionário com as informações
      # necessárias para gerar o script de submissão e, se necessário,
      # o log de execução da aplicação.
      print("❌ Erro ao gerar os dados necessários para gerar o script de "
            "Submissão!")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")

      # Como a aplicação não pode ter a sua execução otimizada, então
      # retornamos False.
      return False

    # Descobre caminho completo do template do script de submissão usado
    # pela aplicação para a qual p usuário está otimizando a execução.
    template_file_path = (BASE_FILES_PATH 
                          / Path(system_config['templates_path']) 
                          / script_config['script_template_name']
    )

    # Usa a função generate_submission_script para gerar ums string
    # com o script de submissão pronto para ser salvo em um arquivo e,
    # se requerido pelo usuário, ser submetido pelo programa de
    # submissão externo.
    template_content = generate_submission_script(template_file_path, 
                                                  template_params)

    # Verifica se ocorreu algum erro ao gerar o dicionário
    # template_params.
    if template_content is None:
      # Se template_params for None, então ocorreu um erro de
      # processamento ao gerar o dicionário com as informações
      # necessárias para gerar o script de submissão e, se necessário,
      # o log de execução da aplicação.
      print("❌ Erro ao gerar gerar o script de Submissão!")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")

      # Como a aplicação não pode ter a sua execução otimizada, então
      # retornamos False.
      return False

    # Se a verbosidade estiver habilitada, imprime na tela o script de
    # submissão gerado.
    # TODO: Será que isso deveria ser uma depuração, com a impressão
    #       somente ocorrendo se DEBUG_CODE for True? 
    if user_args.verbose:      
      print("➡️ Script de submissão: \n")
      print(template_content)
      print()

    # Se a opção -s ou --script for usada, ou se a opção -r ou --run não
    # foi definida, então precisamos salvar o script de configuração em
    # um arquivo definitivo, ou seja, não temporário, que será o
    # fornecido pelo usuário, ou o default definido pela chave 
    # 'default_script_name' do arquivo de configuração do script de
    # otimização.
    if user_args.script or not user_args.run:
      # Salva no arquivo passado como parâmetro ou o nome default 
      # definido no arquivo de configuração do usuário, se o usuário não
      # fornecer um nome pela opção -s ou --script, usa o arquivo com
      # o nome dado na chave 'default_script_name' do dicionário com as
      # configurações do script de otimização. O try é usado para
      # capturar erros de permissão e de E/S ao salvar o arquivo com o
      # script de submissão gerado pelo otimizador com as configurações
      # baseadas na melhor sugestão de configuração.
      try:
        # Verifica se o usuário usou a opção -s ou --script do script de
        # otimização.
        if user_args.script is None:
          # Se não usou a opção -s ou --script, salva o arquivo, no 
          # diretório em que o usuário executou o script de otimização,
          # no arquivo com o nome dado pela chave 'default_script_name'
          # do arquivo de configuração do script de submissão, cuja
          # referência foi salva na variável default_script_name. A 
          # variável script_file_name é definida com o nome do arquivo,
          # garantindo que ele será salvo no diretório corrente em que
          # o usuário executou o script de otimização.
          script_file_name = default_script_name
        else:     
          # Se a opção -s ou --script foi passada pelo usuário como uma
          # das opções do script de otimização, então usa o caminho 
          # completo para o caminho do arquivo, passado pela opção, em
          # que o usuário deseja salvar o script de submissão. A
          # variável script_file_name será definida com o caminho
          # passado pelo usuário na opção.
          script_file_name = user_args.script

        # Cria um ambiente para tentar salvar o arquivo no caminho 
        # definido por script_file_name, lembrando que pode ser um 
        # caminho completo fornecido pelo usuário, ou o nome default do
        # script de submissão, que é salvo no diretório corrente do 
        # usuário. O ambiente define uma referência para o arquivo
        # criado inicialmente vazio na variável script_file.
        with open(script_file_name, "w", encoding="utf-8") as script_file:
          # Salva o conteúdo do script de submissão, que foi salvo como
          # uma string com múltiplas linhas na variável
          # template_content.
          script_file.write(template_content)

        # Informa ao usuário que o script de submissão foi salvo no 
        # arquivo cujo caminho (ou nome) é definido por
        # script_file_name. 
        print(f"➡️ Script de submissão {script_file_name} criado com "
              "sucesso!")

      # Esta exceção ocorre se o usuário não tem permissões para salvar
      # um arquivo no diretório passado pela opção -s ou --script do
      # script de otimização, ou se não tem permissão para reescrever o
      # arquivo, se ele existir e não poder ser alterado.
      except PermissionError as e:
        # Imprime uma mensagem informando o erro de permissão de acesso
        # ao usuário.
        print(f"❌ Erro de permissão ao acessar o arquivo {script_file_name}!")

        # Como não foi possível salvar o script de submissão, retornamos
        # False.
        return False

      # Esta exceção ocorre se ocorreu algum erro de escrita ao salvar o
      # arquivo.
      except IOError as e:
        # Imprime uma mensagem informando o erro de E/S ao salvar o
        # arquivo com o script de submissão.
        print(f"❌ Erro de I/O ao salvar o arquivo {script_file_name}!")
        print(f"❌ Código do erro: {e.errno}; Mensagem: {e.strerror}!")

        # Como não foi possível salvar o script de submissão, retornamos
        # False.
        return False
    else:
      # Se não passamos a opção -s ou --script e a opção -e ou --run,
      # então não devemos salvar o script.
      script_file_name = None

    if user_args.run:
      job_id = submit_submission_script(script_file_name, 
                                        template_content, 
                                        user_config, user_args.verbose)
      if job_id is not None and user_config['enable_submission_log']:
        # Gera o log de submissão do trabalho da aplicação
        # otimizada, que será usado para monitorar o trabalho
        # submetido, e que será salvo em um arquivo de no formato
        # csv, com todas as informações referentes à otimização do
        # trabalho (melhor sugestão de configuração, parâmetros da
        # aplicação passados pelo usuário e parâmetros da
        # aplicação convertidos, nome do trabalho, tempo de
        # execução estimado para a melhor configuração, menor 
        # da variável alvo do modelo auxiliar usado para descobrir
        # a melhor sugestão e ID do trabalho ao ser submetido pelo
        # sbatch).
        submission_log(application_config, 
                        system_config, suggestion, template_params,
                        required_application_params, 
                        user_application_params,
                        application_args[1:], job_id)

    # Como conseguimos fazer todo o processamento, ou sejam obter a 
    # melhor sugestão de configuração, gerar o script de submissão,
    # salvar o script se o usuário desejar, e submeter se o usuário
    # desejar, gerando o log se estiver habilitado pela chave 
    # 'enable_submission_log'do dicionário com as configurações do
    # script de otimização, porque a submissão foi feita com sucesso
    # porque todo o processamento doi feito, então retornamos True.
    return True

  # Captura as exceções que podem ser geradas devido a erros de
  # implementação no código, para garantir que o usuário possa reportar
  # uma mensagem legível se algum bug existir no código do script de
  # otimização.

  # Em algum lugar do código, uma chave incorreta foi usada. Mostra um
  # erro, para o usuário poder reportar, com o nome dessa chave e, se
  # já estiver processando a otimização da aplicação, o nome da
  # aplicação.
  except KeyError as e:
    if application_name is None:
      
      print("❌ Erro ao processar uma das estruturas indexadas por chave, a "
            f"chave {e.args[0]} não existe, ao inicializar as otimizações!")
    else:
      print("❌ Erro ao processar uma das estruturas indexadas por chave, a "
            f"chave {e.args[0]} não existe, ao otimizar a aplicação "
            f"{application_name}!")
      print(f"❌ Chave não encontrada: {e.args[0]}")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção antes do término de todas as operações
    # feitas pelo script de otimização, retorna False.
    return False
  
  # Em algum lugar do código, foi acessado um atributo que não existe
  # em um objeto. Mostra um erro, para o usuário poder reportar e, se
  # já estiver processando a otimização da aplicação, o nome da
  # aplicação.
  except AttributeError as e:
    if application_name is None:
      print("❌ Erro ao acessar um dos objetos internos do script, um dos "
            "seus atributo não existe, ao inicializar as otimizações!")
    else:
      print("❌ Erro ao acessar um dos objetos internos do script, um dos "
            "seus atributo não existe, ao otimizar a aplicação "
            f"{application_name}!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção antes do término de todas as operações
    # feitas pelo script de otimização, retorna False.
    return False

  # Em algum lugar do código, foi usado um valor inválido como parâmetro 
  # de alguma função. Mostra um erro, para o usuário  poder reportar e, 
  # se já estiver processando a otimização da aplicação, o nome da
  # aplicação.
  except ValueError as e:
    if application_name is None:
      print("❌ Parâmetro inválido passado para uma função, ao inicializar as "
            "otimizações!")
    else:
      print("❌ Parâmetro inválido passado para uma função, ao fazer a "
            f"otimização para a aplicação {application_name}!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção antes do término de todas as operações
    # feitas pelo script de otimização, retorna False.
    return False

  # Em algum lugar do código, foi usado um tipo inválido em alguma
  # operação como, por exemplo, somar um inteiro com uma string. Mostra 
  # um erro, para o usuário  poder reportar e, se já estiver 
  # processando a otimização da aplicação, o nome da aplicação.
  except TypeError as e:
    if application_name is None:
      print("❌ Erro ao inicializar ou usar estruturas internas do script, ao "
            "inicializar as otimizações!")
    else:
      print("❌ Erro ao inicializar ou usar estruturas internas do script, ao "
            f"fazer a otimização para a aplicação {application_name}!")
    print(f"❌ Erro gerado: '{e.args[0]}'")  
    print("❌ Por favor, reporte este erro ao administrador do sistema!")

    # Como ocorreu uma exceção antes do término de todas as operações
    # feitas pelo script de otimização, retorna False.
    return False

  # Em algum lugar do código, ocorreu uma exceção inesperada. Mostra um 
  # erro, para o usuário  poder reportar com as informações da exceção 
  # e, se já estiver processando a otimização da aplicação, o nome da
  # aplicação.
  except Exception as e:
    if application_name is None:
      print("❌ Erro desconhecido ao começar a fazer as otimizações!")
    else:  
      print("❌ Erro desconhecido ao fazer a otimização da aplicação "
            f"{application_name}!")
    print(f"❌ Parâmetros do erro: {e.args}!")
    print("❌ Por favor, reporte este erro ao administrador do sistema!")
    # Como ocorreu uma exceção antes do término de todas as operações
    # feitas pelo script de otimização, retorna False.
    return False

def process_script_options(configs_file_path, system_config, 
                           applications_configs, user_config, 
                           application_id, application_args,  
                           predictors_info_config, user_args):
  """
  Função

  Parâmetros:
    configs_file_path (Path): Objeto da classe Path representando o
                              caminho completo em que todas os arquivos
                              de configuração são salvos.
    system_config (dict): Dicionário com as configurações gerais
                          relacionadas aos scripts de otimização e de
                          treinamento. No caso da função, iremos usar
                          chave 'predictors_path' com o nome do
                          diretório em que os arquivos pickle com os
                          preditores para cada aplicação são 
                          armazenados, e a chave 'templates_path' com o
                          nome do diretório em que são armazenados os
                          arquivos modelo (template) do script de 
                          submissão para cada aplicação que pode ter a
                          sua execução otimizada pelo script de
                          otimização.
    applications_config (dict): Dicionário com todas as configurações
                                das aplicações que podem ser otimizadas
                                pelo script de otimização, sendo que
                                cada chave, associada e identificando
                                uma aplicação, tem uma referência para o
                                dicionário com as configurações dessa
                                aplicação.
    user_config (dict): Dicionário com as configurações do script de
                        otimização.
    application_id (str): Nome interno da aplicação que o usuário deseja
                          otimizar, se não usou a opção -l ou --list, 
                          ou None se usou a opção -l ou --list.                        
    application_args list[str]: Lista com todos os parâmetros da 
                                aplicação passados pelo usuário. A 
                                lista inclui o primeiro parâmetro, o
                                nome da aplicação.
    predictors_info_config (dict): Dicionário com as informações dos
                                   preditores, que é usado para ler os 
                                   preditores usados para fazer a 
                                   sugestão da melhor configuração de
                                   execução das aplicações. Cada
                                   aplicação tem um preditor, definido 
                                   por uma chave do dicionário igual ao
                                   nome da aplicação e o valor sendo o
                                   nome do arquivo que armazena o
                                   preditor no diretório de preditores.
    user_args (NameSpace): Objeto da classe NameSpace com os parâmetros
                           do script, que terão os valores passados pelo
                           usuário, se ele definiu o parâmetro, ou o 
                           valor default, se o usuário não definiu o 
                           parâmetro. 
    
  Retorna:
    bool: True se tivemos sucesso em listar as aplicações que podem ser
          otimizadas, se o usuário usou a opção -l ou -list, ou se o
          usuário usou o script de otimização para efetivamente otimizar
          a execução da aplicação, e False se a listagem não pode ser
          gerada ou não foi possível otimizar a execução da aplicação.
  """
  # Verifica se o usuário somente deseja obter quais aplicações podem
  # ter as suas execuções otimizadas pelo script de otimização.
  if user_args.list:
    # Se o usuário somente deseja listar as aplicações, usa a função
    # list_applications para listar todas as aplicações definidas pelas
    # chaves do dicionário com as configurações das aplicações 
    # applications_configs, sendo que a função retornará True se a lista
    # foi gerada com sucesso.
    status = list_applications(applications_configs)

    # Se a função retornou False, então como ocorreu algum erro ao
    # mostrar a lista de aplicações, imprimimos uma mensagem reportando
    # o erro ao usuário.
    if not status:
      print("❌ Erro ao listar as aplicações que podem ter as suas execuções "
            "otimizadas pelo script de otimização!")
  elif application_args and application_id:
    # Se foram definidos parâmetros para a aplicação, então o usuário
    # deseja otimizar uma aplicação, definida pelo primeiro parâmetro
    # da lista de parâmetros application_args. Logo, chamamos a função
    # optimize_application para gerar, baseado nas possíveis
    # configurações, sejam as utilizadas ao treinar os modelos da 
    # aplicação ou obtidas pelas possíveis combinações das componentes
    # de uma configuração customizadas pelo usuário usando as opções
    # do script de otimização, para escolher a melhor sugestão de
    # configuração, imprimi-la, se o usuário desejar, gerar um script de
    # submissão, se o usuário usou a opção para definir o nome do
    # arquivo do script ou o nome default se não desejar submeter 
    # automaticamente os script e, se requisitou, submeter
    # automaticamente o script. Se todas as operações foram executadas
    # com sucesso, a função retorna True.
    status = optimize_application(configs_file_path, system_config, 
                                  applications_configs[application_id], 
                                  application_id, user_config, 
                                  application_args, predictors_info_config, 
                                  user_args)

    # Se a função retornou False, então como ocorreu algum erro ao
    # otimizar a execução da aplicação, imprimimos uma mensagem 
    # reportando o erro ao usuário.
    if not status:
      print("❌ Erro ao otimizar a execução da aplicação "
            f"{application_args[0]}!")
  else:
    # Por enquanto, aqui seria o caso de não ser usada a opção -l ou 
    # --list e de não serem passados o nome da aplicação e seus
    # parâmetros. Como nenhuma operação foi feita, retornamos True.
    status = True

  # Retorna se a operação executada pela função (listar as aplicações ou
  # otimizar a execução da aplicação), foi (True) ou não (False), 
  # executada como sucesso.
  return status   

"""
Inicialização do script de otimização, em que a função read_configs para
ler os arquivos de configuração é chamada e, caso nenhum erro ocorra, a 
função process_script_args é chamada para processar as opções do script 
de otimização e, finalmente, também se nenhum erro ocorrer, a função 
process_script_options que ou mostra a listagem das aplicações que podem
ter as suas execuções otimizada, ou otimiza a execução de uma aplicação. 
"""

# Lê todos os arquivos de configuração necessários à execução do script
# de otimização. A função retorna o seguinte, sendo que será retornado
# None para um dos retornos se ocorreu algum erro ao obter o que é
# descrito para o retorno:
#
# configs_file_path: String com o caminho completo do diretório base dos
#                    script de otimização e de treinamento, em que
#                    estarão todos os arquivos de configuração, arquivos
#                    auxiliares, os arquivos binários no formato pickle
#                    dos preditores de todas as aplicações que podem ter
#                    as suas execuções otimizadas, e todos os arquivos
#                    em Python usados pelo script de otimização.
# system_config: Dicionário com as configurações do sistema, usadas
#                pelos scripts de otimização e de treinamento.
# applications_configs: Dicionário com uma chave para cada aplicação,
#                       que referencia o dicionário com as configurações
#                       da aplicação associada à chave.
# user_config: Dicionário com as configurações do script de otimização.
# predictors_info_config: Dicionário em que, no dicionário 
#                         applications_configs, cada chave está 
#                         associada a uma aplicação, e cuja referência é
#                         o nome do arquivo binário, no formato pickle,
#                         com os modelos treinados para a aplicação.
(
  configs_file_path, 
  system_config, 
  applications_configs, 
  user_config, 
  predictors_info_config
) = read_configs(verbose=DEBUG_CODE)

# Verifica se ocorreu algum erro ao obter as informações descritas
# anteriormente. Se ocorreu um erro ao obter uma das configurações, será
# retornado None para a configuração que gerou o erro e, se for o caso,
# as configurações que não puderam ser lidas devido ao erro.
if any(
  v is None for v in [
    configs_file_path,
    system_config, 
    applications_configs, 
    user_config, 
    predictors_info_config
    ]
  ):
  # Como ocorre um erro ao processar pelo menos uma das configurações,
  # imprime a mensagem informando o erro ao usuário.
  print("❌ Erro ao processar um dos arquivos de configuração.")
  print("❌ Por favor, reporte este erro ao administrador do sistema!")

  # Aborta execução do script com o código de erro -1, erro ao ler uma
  # ou mais configurações do script de otimização.
  exit(-1)

# Processa a linha de comando do script de otimização, dividindo essa
# linha entre os parâmetros do script, à esquerda do separador "--" e os
# parâmetros da aplicação à direita do separador, usando a função 
# process_script_args. Se o separador não for usado, toda linha de 
# comando será considerada como parâmetros do script. A função retorna o
# seguinte, sendo que será retornado None para parâmetro cuja referência 
# é salva em user_args se ocorreu algum erro ao processar os parâmetros:
#
# user_args: Objeto do tipo argparse.Namespace com as opções do script
#            de otimização passadas pelos usuários.
# application_args: Lista com os parâmetros da aplicação sendo cada um
#                   deles uma string. Se o separador "--" não foi 
#                   definido. será uma lista vazia.
# application_id: Identificador da aplicação, se o nome da aplicação 
#                 passado pelo usuário é um executável válido para uma
#                 das aplicações que podem ter as suas execuções 
#                 otimizadas ou None em caso contrário ou também se o 
#                 usuário não passou um nome de aplicação.
user_args, application_args, application_id = process_args(
  applications_configs
)

# Verifica se algum erro ocorreu ao processar os parâmetros do script de
# otimização. 
if user_args is None:
  # Como a função process_script_args já imprime as mensagens de erro
  # quando ocorre algum erro ao processar as opções do script, então
  # abortamos o script com o código de erro -2, erro ao processar as
  # opções do script de otimização.
  exit(-2)

# Chama a função process_script_options para, dependo do que o usuário
# definiu na linha de comando, ou listar todas as aplicações que podem
# ter as suas execuções otimizadas, ou otimizar a execução da aplicação,
# salvando o script em um arquivo e submetendo ele, dependendo das 
# opções passadas ao script de submissão pelo usuário.
status = process_script_options(configs_file_path, system_config, 
                                applications_configs, user_config, 
                                application_id, application_args, 
                                predictors_info_config, user_args)

# Verifica se algum erro ocorreu ao listar as aplicações ou otimizar a
# execução da aplicação, salvar o script, ou submeter o script.
if not status:
  # Como a função process_script_options já imprime as mensagens de erro
  # quando ocorre algum erro ao listar as aplicações ou ao otimizar a
  # execução da aplicação, salvar o script, ou submeter o script
  # processar as opções do script, então abortamos o script com o código 
  # de erro -3, erro ao listar as aplicações ou otimizar a execução da
  # aplicação.
  exit(-3)
